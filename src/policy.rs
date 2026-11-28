//! Reservations and claims: which GPUs each user may lease.

use std::collections::BTreeMap;
use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

/// Which GPUs each user may lease. It lives in the lease directory as
/// `policy.json`, so every user sees the same one. Without that file, nothing
/// is reserved or claimed. GPUs are named by UUID, so a claim or reservation
/// stays with its card when the driver renumbers the GPUs.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Policy {
    /// GPUs kept out of every user's pool, by UUID, with the reason.
    #[serde(default)]
    pub reserved: BTreeMap<String, String>,
    /// GPUs kept for one user each, by UUID, with the user's name.
    #[serde(default)]
    pub claims: BTreeMap<String, String>,
}

/// Why a user may not lease a GPU.
#[derive(Debug, PartialEq)]
pub enum Barrier {
    Reserved(String),
    ClaimedBy(String),
}

impl Policy {
    /// Why `user` may not lease the GPU with UUID `gpu`, if they may not.
    /// `allow_reserved` lifts reservations, and `ignore_claims` lifts other
    /// users' claims.
    pub fn barrier(
        &self,
        gpu: &str,
        user: &str,
        allow_reserved: bool,
        ignore_claims: bool,
    ) -> Option<Barrier> {
        if let Some(note) = self.reserved.get(gpu)
            && !allow_reserved
        {
            return Some(Barrier::Reserved(note.clone()));
        }
        match self.claims.get(gpu) {
            Some(owner) if owner != user && !ignore_claims => {
                Some(Barrier::ClaimedBy(owner.clone()))
            }
            _ => None,
        }
    }

    /// What `user` sets aside by taking the GPU with UUID `gpu`, with
    /// `reason` as the reason given.
    pub fn overrides(&self, gpu: &str, user: &str, reason: Option<&str>) -> Vec<Override> {
        let mut overrides = Vec::new();
        if let Some(note) = self.reserved.get(gpu) {
            overrides.push(Override::Reservation {
                note: note.clone(),
                reason: reason.map(String::from),
            });
        }
        if let Some(owner) = self.claims.get(gpu).filter(|owner| *owner != user) {
            overrides.push(Override::Claim {
                owner: owner.clone(),
                reason: reason.unwrap_or_default().to_string(),
            });
        }
        overrides
    }
}

/// Policy that a lease set aside to take its GPU, and why.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum Override {
    /// Another user's claim, taken with `--ignore-claims`.
    Claim { owner: String, reason: String },
    /// A reservation, taken with `--allow-reserved` or around it with
    /// GPU_LEASE_RESERVED.
    Reservation {
        note: String,
        reason: Option<String>,
    },
}

impl fmt::Display for Override {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Override::Claim { owner, reason } => write!(f, "{owner}'s claim: {reason}"),
            Override::Reservation { note, reason } => {
                write!(f, "the reservation \"{note}\"")?;
                match reason {
                    Some(reason) => write!(f, ": {reason}"),
                    None => Ok(()),
                }
            }
        }
    }
}

/// The most GPUs a list may name. No machine has nearly this many, and the cap
/// stops a typo such as `0-4000000000` from taking minutes and gigabytes.
const MOST_GPUS: usize = 1024;

/// GPU indices as a user writes them, such as `1,4-6`, kept in the order
/// given and without repeats. A range may run down, as in `6-4`.
#[derive(Clone, Debug, PartialEq)]
pub struct GpuList(pub Vec<u32>);

impl FromStr for GpuList {
    type Err = String;

    fn from_str(spec: &str) -> Result<Self, Self::Err> {
        let index = |s: &str| {
            s.trim()
                .parse::<u32>()
                .map_err(|_| format!("not a GPU index: {s:?}"))
        };
        let mut gpus = Vec::new();
        for part in spec.split(',').filter(|part| !part.trim().is_empty()) {
            let too_many = || format!("{spec:?} names more than {MOST_GPUS} GPUs");
            let range: Vec<u32> = match part.split_once('-') {
                Some((from, to)) => {
                    let (from, to) = (index(from)?, index(to)?);
                    if from.abs_diff(to) as usize >= MOST_GPUS {
                        return Err(too_many());
                    }
                    if from <= to {
                        (from..=to).collect()
                    } else {
                        (to..=from).rev().collect()
                    }
                }
                None => vec![index(part)?],
            };
            for gpu in range {
                if !gpus.contains(&gpu) {
                    if gpus.len() == MOST_GPUS {
                        return Err(too_many());
                    }
                    gpus.push(gpu);
                }
            }
        }
        if gpus.is_empty() {
            return Err(format!("no GPU indices in {spec:?}"));
        }
        Ok(GpuList(gpus))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    proptest::proptest! {
        #[test]
        fn any_text_parses_as_a_gpu_list_or_fails_cleanly(spec in "\\PC{0,40}") {
            let _ = spec.parse::<GpuList>();
        }

        #[test]
        fn a_parsed_gpu_list_has_no_repeats_and_stays_small(
            spec in "([0-9]{1,10}(-[0-9]{1,10})?,){1,6}"
        ) {
            if let Ok(GpuList(gpus)) = spec.parse::<GpuList>() {
                let mut unique = gpus.clone();
                unique.sort_unstable();
                unique.dedup();
                proptest::prop_assert_eq!(unique.len(), gpus.len());
                proptest::prop_assert!(gpus.len() <= MOST_GPUS);
            }
        }
    }

    fn policy() -> Policy {
        Policy {
            reserved: BTreeMap::from([("GPU-0".into(), "maintenance".into())]),
            claims: BTreeMap::from([("GPU-4".into(), "alice".into())]),
        }
    }

    #[test]
    fn the_default_sets_nothing_aside() {
        let policy = Policy::default();
        assert!(policy.reserved.is_empty());
        assert!(policy.claims.is_empty());
    }

    #[test]
    fn a_reservation_bars_everyone_unless_lifted() {
        let barred = Some(Barrier::Reserved("maintenance".into()));
        assert_eq!(policy().barrier("GPU-0", "alice", false, false), barred);
        assert_eq!(
            policy().barrier("GPU-0", "alice", false, true),
            barred,
            "claims only"
        );
        assert_eq!(policy().barrier("GPU-0", "alice", true, false), None);
    }

    #[test]
    fn a_claim_bars_everyone_but_its_owner_unless_ignored() {
        assert_eq!(
            policy().barrier("GPU-4", "bob", false, false),
            Some(Barrier::ClaimedBy("alice".into()))
        );
        assert_eq!(policy().barrier("GPU-4", "alice", false, false), None);
        assert_eq!(policy().barrier("GPU-4", "bob", false, true), None);
        assert_eq!(policy().barrier("GPU-5", "bob", false, false), None);
    }

    #[test]
    fn taking_a_gpu_overrides_its_reservation_and_another_users_claim() {
        let both = Policy {
            reserved: BTreeMap::from([("GPU-4".into(), "maintenance".into())]),
            ..policy()
        };

        assert_eq!(
            both.overrides("GPU-4", "bob", Some("deadline")),
            [
                Override::Reservation {
                    note: "maintenance".into(),
                    reason: Some("deadline".into())
                },
                Override::Claim {
                    owner: "alice".into(),
                    reason: "deadline".into()
                },
            ]
        );
        assert_eq!(
            policy().overrides("GPU-4", "alice", None),
            [],
            "your own claim"
        );
        assert_eq!(policy().overrides("GPU-5", "bob", None), []);
    }

    #[test]
    fn an_override_reads_as_what_was_set_aside_and_why() {
        let claim = Override::Claim {
            owner: "alice".into(),
            reason: "deadline".into(),
        };
        let reservation = Override::Reservation {
            note: "maintenance".into(),
            reason: None,
        };

        assert_eq!(claim.to_string(), "alice's claim: deadline");
        assert_eq!(reservation.to_string(), "the reservation \"maintenance\"");
        assert_eq!(
            serde_json::to_value(&reservation).unwrap(),
            serde_json::json!({"kind": "reservation", "note": "maintenance", "reason": null})
        );
    }

    #[test]
    fn a_policy_file_may_leave_out_either_map() {
        let policy: Policy = serde_json::from_str(r#"{"claims": {"GPU-3": "bob"}}"#).unwrap();
        assert!(policy.reserved.is_empty());
        assert_eq!(policy.claims["GPU-3"], "bob");
    }

    #[test]
    fn a_huge_range_is_refused_at_once() {
        assert!("0-4000000000".parse::<GpuList>().is_err());
        assert!("4000000000-0".parse::<GpuList>().is_err());
    }

    #[test]
    fn gpu_lists_keep_order_and_drop_repeats() {
        let parse = |s: &str| s.parse::<GpuList>().map(|list| list.0);
        assert_eq!(parse("3"), Ok(vec![3]));
        assert_eq!(parse("1,4-6"), Ok(vec![1, 4, 5, 6]));
        assert_eq!(parse("7,6"), Ok(vec![7, 6]));
        assert_eq!(parse("6-4,5,1"), Ok(vec![6, 5, 4, 1]));
        assert_eq!(parse(" 2 , 2 "), Ok(vec![2]));
        assert!(parse("x").is_err());
        assert!(parse("1-").is_err());
        assert!(parse(",").is_err());
    }
}
