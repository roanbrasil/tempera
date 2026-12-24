//! Worker supervision helpers: per-run deadlines, liveness checks and kill
//! escalation (#96).

use std::time::{Duration, Instant};

/// Escalation step returned by [`RunSupervisor::check`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SupervisionAction {
    Continue,
    /// Gracefully ask the worker process group to stop (`SIGTERM`).
    SendTerm,
    /// Worker exceeded the grace period after `SIGTERM`; force-kill (`SIGKILL`).
    SendKill,
}

/// Tracks liveness, run deadline and `SIGTERM -> SIGKILL` escalation for one
/// worker run.
#[derive(Debug, Clone)]
pub struct RunSupervisor {
    started_at: Instant,
    deadline: Duration,
    idle_timeout: Duration,
    grace_period: Duration,
    last_heartbeat: Instant,
    term_sent_at: Option<Instant>,
}

impl RunSupervisor {
    pub fn new(deadline: Duration, idle_timeout: Duration, grace_period: Duration) -> Self {
        let now = Instant::now();
        Self {
            started_at: now,
            deadline,
            idle_timeout,
            grace_period,
            last_heartbeat: now,
            term_sent_at: None,
        }
    }

    pub fn record_heartbeat(&mut self, now: Instant) {
        self.last_heartbeat = now;
    }

    pub fn check(&mut self, now: Instant) -> SupervisionAction {
        if let Some(sent) = self.term_sent_at {
            return if now.duration_since(sent) >= self.grace_period {
                SupervisionAction::SendKill
            } else {
                SupervisionAction::Continue
            };
        }
        let over_deadline = now.duration_since(self.started_at) >= self.deadline;
        let stale_heartbeat = now.duration_since(self.last_heartbeat) >= self.idle_timeout;
        if over_deadline || stale_heartbeat {
            self.term_sent_at = Some(now);
            SupervisionAction::SendTerm
        } else {
            SupervisionAction::Continue
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn escalates_from_term_to_kill_on_deadline() {
        let mut sup = RunSupervisor::new(
            Duration::from_secs(60),
            Duration::from_secs(30),
            Duration::from_secs(10),
        );
        let t0 = sup.started_at;
        assert_eq!(
            sup.check(t0 + Duration::from_secs(10)),
            SupervisionAction::Continue
        );
        sup.record_heartbeat(t0 + Duration::from_secs(20));
        assert_eq!(
            sup.check(t0 + Duration::from_secs(40)),
            SupervisionAction::Continue
        );
        sup.record_heartbeat(t0 + Duration::from_secs(45));
        assert_eq!(
            sup.check(t0 + Duration::from_secs(60)),
            SupervisionAction::SendTerm
        );
        assert_eq!(
            sup.check(t0 + Duration::from_secs(65)),
            SupervisionAction::Continue
        );
        assert_eq!(
            sup.check(t0 + Duration::from_secs(70)),
            SupervisionAction::SendKill
        );
    }

    #[test]
    fn stale_heartbeat_triggers_term() {
        let mut sup = RunSupervisor::new(
            Duration::from_secs(300),
            Duration::from_secs(20),
            Duration::from_secs(5),
        );
        let t0 = sup.started_at;
        assert_eq!(
            sup.check(t0 + Duration::from_secs(19)),
            SupervisionAction::Continue
        );
        assert_eq!(
            sup.check(t0 + Duration::from_secs(20)),
            SupervisionAction::SendTerm
        );
        assert_eq!(
            sup.check(t0 + Duration::from_secs(25)),
            SupervisionAction::SendKill
        );
    }
}
