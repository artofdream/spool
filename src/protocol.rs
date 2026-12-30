use serde::{Deserialize, Serialize};
use std::{
    collections::{HashMap, HashSet},
    io::Write,
    time::{SystemTime, UNIX_EPOCH},
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Policy {
    boards: Vec<String>,
    max_sends: usize,
    max_recipients: usize,
    max_chars: usize,
    max_read: usize,
    // Omitted for legacy swarms. When present every identity needs an entry.
    access: Option<HashMap<String, Access>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Access {
    direct: HashSet<String>,
    read: HashSet<String>,
    post: HashSet<String>,
    model: Option<String>,
    // The host can fan a request out to many inboxes without raising agent budgets.
    max_sends: Option<usize>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Send {
    #[serde(default)]
    pub message_type: Option<String>,
    pub message: String,
    pub recipient_ids: Option<Vec<String>>,
    pub board: Option<String>,
}

#[derive(Serialize)]
pub struct Message {
    message_type: String,
    id: usize,
    at: u64,
    sender: String,
    recipient_ids: Vec<String>,
    board: Option<String>,
    message: String,
}

pub struct Bus<W> {
    policy: Policy,
    agents: HashMap<String, usize>,
    inboxes: Vec<Vec<usize>>,
    boards: HashMap<String, Vec<usize>>,
    sent: Vec<usize>,
    log: Vec<Message>,
    writer: W,
}

impl<W: Write> Bus<W> {
    pub fn new(ids: Vec<String>, policy: Policy, writer: W) -> Result<Self, String> {
        let n = ids.len();
        let agents: HashMap<_, _> = ids.into_iter().zip(0..).collect();
        if n == 0 || n != agents.len() || agents.keys().any(|id| id.trim().is_empty()) {
            return Err("agent IDs must be unique and nonempty".into());
        }
        let boards: HashMap<_, _> = policy.boards.iter().map(|b| (b.clone(), vec![])).collect();
        if let Some(access) = &policy.access
            && (access.len() != n
                || access.iter().any(|(id, rules)| {
                    !agents.contains_key(id)
                        || rules.direct.iter().any(|to| !agents.contains_key(to))
                        || rules
                            .read
                            .union(&rules.post)
                            .any(|b| !boards.contains_key(b))
                }))
        {
            return Err("invalid permissions or missing agent policy".into());
        }
        Ok(Self {
            agents,
            inboxes: vec![vec![]; n],
            boards,
            policy,
            sent: vec![0; n],
            log: vec![],
            writer,
        })
    }

    pub fn index(&self, agent: &str) -> Result<usize, String> {
        self.agents
            .get(agent)
            .copied()
            .ok_or_else(|| "unknown agent".into())
    }

    pub fn inference_index(&self, agent: &str, model: Option<&str>) -> Result<usize, String> {
        let index = self.index(agent)?;
        if let Some(access) = &self.policy.access
            && (model.is_none() || access[agent].model.as_deref() != model)
        {
            return Err("model unavailable for this agent".into());
        }
        Ok(index)
    }

    pub fn send(&mut self, sender: &str, body: Send) -> Result<&Message, String> {
        let from = self.index(sender)?;
        let access = self.policy.access.as_ref().map(|rules| &rules[sender]);
        let budget = access
            .and_then(|a| a.max_sends)
            .unwrap_or(self.policy.max_sends);
        if self.sent[from] >= budget {
            return Err("send budget exceeded".into());
        }
        if body.message.trim().is_empty() || body.message.chars().count() > self.policy.max_chars {
            return Err("invalid message length".into());
        }
        let message_type = body.message_type.unwrap_or_else(|| "message".to_owned());
        if message_type.is_empty()
            || message_type.len() > 48
            || !message_type
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_')
        {
            return Err("invalid message type".into());
        }
        // Resolve the entire address list before logging or delivering anything.
        let mut destinations = Vec::new();
        match (&body.board, &body.recipient_ids) {
            (Some(board), None) if self.boards.contains_key(board) => {
                if access.is_some_and(|a| !a.post.contains(board)) {
                    return Err("board posting denied".into());
                }
            }
            (None, Some(ids)) if !ids.is_empty() && ids.len() <= self.policy.max_recipients => {
                let mut seen = HashSet::new();
                for id in ids {
                    if access.is_some_and(|a| !a.direct.contains(id)) {
                        return Err("direct message denied".into());
                    }
                    if id == sender || !seen.insert(id) {
                        return Err("duplicate recipient or self-send".into());
                    }
                    destinations.push(self.index(id)?);
                }
            }
            _ => return Err("choose one known board or a bounded list of recipients".into()),
        }

        let i = self.log.len();
        let msg = Message {
            message_type,
            id: i + 1,
            at: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_millis() as u64,
            sender: sender.to_owned(),
            recipient_ids: body.recipient_ids.unwrap_or_default(),
            board: body.board,
            message: body.message,
        };
        writeln!(self.writer, "{}", serde_json::to_string(&msg).unwrap())
            .map_err(|e| e.to_string())?;
        for to in destinations {
            self.inboxes[to].push(i);
        }
        if let Some(key) = &msg.board {
            self.boards.get_mut(key).unwrap().push(i);
        }
        self.sent[from] += 1;
        self.log.push(msg);
        Ok(&self.log[i])
    }

    pub fn read(
        &self,
        agent: &str,
        board: Option<&str>,
        after: usize,
    ) -> Result<Vec<&Message>, String> {
        let index = self.index(agent)?;
        let indices = match board {
            None => &self.inboxes[index],
            Some(b)
                if self
                    .policy
                    .access
                    .as_ref()
                    .is_some_and(|a| !a[agent].read.contains(b)) =>
            {
                return Err("board read denied".into());
            }
            Some(b) => self.boards.get(b).ok_or("unknown board")?,
        };
        // IDs start at 1. Return the newest bounded window in chronological order.
        let start = indices.len().saturating_sub(self.policy.max_read);
        Ok(indices[start..]
            .iter()
            .filter(|&&i| i >= after)
            .map(|&i| &self.log[i])
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> Bus<Vec<u8>> {
        let policy = Policy {
            access: None,
            boards: vec!["research".into()],
            max_sends: 2,
            max_recipients: 2,
            max_chars: 12,
            max_read: 2,
        };
        Bus::new(
            ["a", "b", "c", "d"].map(str::to_string).to_vec(),
            policy,
            Vec::new(),
        )
        .unwrap()
    }

    fn private(ids: &[&str]) -> Send {
        Send {
            message_type: None,
            message: "private".into(),
            recipient_ids: Some(ids.iter().map(|s| s.to_string()).collect()),
            board: None,
        }
    }

    #[test]
    fn explicit_access_requires_a_complete_policy_and_checks_all_targets() {
        let ids = vec!["a".to_string(), "b".to_string(), "c".to_string()];
        let mut policy = fixture().policy;
        let rule = || Access {
            direct: HashSet::from(["b".to_string()]),
            read: HashSet::new(),
            post: HashSet::new(),
            model: Some("small".into()),
            max_sends: None,
        };
        policy.access = Some(HashMap::from([("a".into(), rule()), ("b".into(), rule())]));
        assert!(Bus::new(ids.clone(), policy, Vec::new()).is_err());

        let mut policy = fixture().policy;
        policy.access = Some(ids.iter().map(|id| (id.clone(), rule())).collect());
        let mut bus = Bus::new(ids, policy, Vec::new()).unwrap();
        assert!(bus.send("a", private(&["b", "c"])).is_err());
        assert!(bus.read("b", None, 0).unwrap().is_empty());
        assert!(bus.writer.is_empty());
        assert!(bus.inference_index("a", Some("large")).is_err());
        assert!(bus.inference_index("a", None).is_err());
        assert!(bus.inference_index("a", Some("small")).is_ok());
        assert!(bus.send("a", private(&["b"])).is_ok());
    }

    #[test]
    fn per_sender_budget_does_not_raise_other_agents_limits() {
        let ids = vec!["user".to_string(), "peer".to_string()];
        let mut policy = fixture().policy;
        let allow = |recipient: &str, max_sends| Access {
            direct: HashSet::from([recipient.to_string()]),
            read: HashSet::new(),
            post: HashSet::new(),
            model: None,
            max_sends,
        };
        policy.access = Some(HashMap::from([
            ("user".into(), allow("peer", Some(3))),
            ("peer".into(), allow("user", None)),
        ]));
        let mut bus = Bus::new(ids, policy, Vec::new()).unwrap();
        for _ in 0..2 {
            bus.send("user", private(&["peer"])).unwrap();
            bus.send("peer", private(&["user"])).unwrap();
        }
        bus.send("user", private(&["peer"])).unwrap();
        assert!(bus.send("user", private(&["peer"])).is_err());
        assert!(bus.send("peer", private(&["user"])).is_err());
    }

    #[test]
    fn reject_invalid_sets_atomically() {
        let mut bus = fixture();
        for bad in [
            vec![],
            vec!["b", "?"],
            vec!["a"],
            vec!["b", "b"],
            vec!["b", "c", "d"],
        ] {
            assert!(bus.send("a", private(&bad)).is_err());
        }
        assert!(bus.read("b", None, 0).unwrap().is_empty());
        assert!(bus.writer.is_empty());
        bus.send("a", private(&["b", "c"])).unwrap();
        assert_eq!(bus.read("b", None, 0).unwrap()[0].id, 1);
        assert_eq!(bus.read("c", None, 0).unwrap()[0].sender, "a");
        assert!(bus.read("d", None, 0).unwrap().is_empty());
        assert!(bus.read("?", None, 0).is_err());
        assert!(bus.read("a", Some("research"), 0).unwrap().is_empty());
    }

    #[test]
    fn invalid_types_do_not_consume_the_send_budget() {
        let mut bus = fixture();
        for kind in ["", "a b", "x\ny", &"x".repeat(49)] {
            let mut body = private(&["b"]);
            body.message_type = Some(kind.to_owned());
            assert!(bus.send("a", body).is_err());
        }
        let first = bus.send("a", private(&["b"])).unwrap();
        assert_eq!(first.id, 1);
        assert_eq!(first.message_type, "message");
    }

    #[test]
    fn budget_cursor_and_log() {
        let mut bus = fixture();
        let board = |m: &str| Send {
            message_type: Some("final_answer".into()),
            message: m.into(),
            recipient_ids: None,
            board: Some("research".into()),
        };
        assert!(bus.send("a", board("too long a message")).is_err());
        assert!(bus.send("a", board(" ")).is_err());
        bus.send("a", board("one")).unwrap();
        bus.send("b", board("two")).unwrap();
        bus.send("a", board("three")).unwrap();
        assert!(bus.send("a", board("four")).is_err());
        let window = bus.read("d", Some("research"), 0).unwrap();
        assert_eq!(window.len(), 2);
        assert_eq!(window[0].id, 2);
        assert_eq!(window[0].message_type, "final_answer");
        assert_eq!(bus.read("c", Some("research"), 2).unwrap()[0].id, 3);
        assert_eq!(String::from_utf8(bus.writer).unwrap().lines().count(), 3);
    }
}
