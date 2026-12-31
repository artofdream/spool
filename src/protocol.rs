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
    // Only the trusted host can enable dynamic identities or assign their model.
    spawn: Option<SpawnRules>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SpawnRules {
    root: String,
    model: String,
    max_agents: usize,
    max_children: usize,
    max_depth: usize,
    max_calls: usize,
    first: Link,
    nested: Link,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Link {
    direct: bool,
    down_board: bool,
    up_board: bool,
}

#[derive(Default)]
struct Branch {
    depth: usize,
    children: usize,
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
    branches: HashMap<String, Branch>,
    calls: usize,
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
        let mut branches = HashMap::new();
        if let Some(s) = &policy.spawn {
            if policy.access.is_none()
                || !agents.contains_key(&s.root)
                || s.model.trim().is_empty()
                || s.max_agents == 0
                || s.max_calls == 0
                || [&s.first, &s.nested]
                    .iter()
                    .any(|edge| !(edge.direct || edge.down_board && edge.up_board))
            {
                return Err("invalid spawn policy".into());
            }
            branches.insert(s.root.clone(), Branch::default());
        }
        Ok(Self {
            agents,
            inboxes: vec![vec![]; n],
            boards,
            policy,
            sent: vec![0; n],
            branches,
            calls: 0,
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

    /// Register a new identity and exactly one parent link. The caller cannot
    /// supply an ID, model, board, or additional permissions.
    pub fn spawn(&mut self, parent: &str) -> Result<String, String> {
        let rules = self.policy.spawn.as_ref().ok_or("spawning disabled")?;
        let number = self.branches.len();
        let branch = self.branches.get_mut(parent).ok_or("spawning denied")?;
        if number >= rules.max_agents
            || branch.depth >= rules.max_depth
            || branch.children >= rules.max_children
        {
            return Err("spawn limit exceeded".into());
        }
        let child = format!("specialist-{number:05}");
        let board = format!("branch-{number:05}");
        if self.agents.contains_key(&child) || self.boards.contains_key(&board) {
            return Err("spawn identity collision".into());
        }
        let link = if branch.depth == 0 {
            &rules.first
        } else {
            &rules.nested
        };
        let access = self.policy.access.as_mut().ok_or("missing permissions")?;
        let senior = access.get_mut(parent).ok_or("missing parent")?;
        let mut junior = Access {
            direct: HashSet::new(),
            read: HashSet::new(),
            post: HashSet::new(),
            model: Some(rules.model.clone()),
            max_sends: None,
        };
        if link.direct {
            senior.direct.insert(child.clone());
            junior.direct.insert(parent.to_owned());
        }
        if link.down_board {
            senior.post.insert(board.clone());
            junior.read.insert(board.clone());
        }
        if link.up_board {
            junior.post.insert(board.clone());
            senior.read.insert(board.clone());
        }
        if link.down_board || link.up_board {
            self.boards.insert(board, Vec::new());
        }
        let depth = branch.depth + 1;
        branch.children += 1;
        self.branches
            .insert(child.clone(), Branch { depth, children: 0 });
        access.insert(child.clone(), junior);
        self.agents.insert(child.clone(), self.inboxes.len());
        self.inboxes.push(Vec::new());
        self.sent.push(0);
        Ok(child)
    }

    pub fn inference_index(&mut self, agent: &str, model: Option<&str>) -> Result<usize, String> {
        let index = self.index(agent)?;
        if let Some(access) = &self.policy.access
            && (model.is_none() || access[agent].model.as_deref() != model)
        {
            return Err("model unavailable for this agent".into());
        }
        if let Some(rules) = &self.policy.spawn {
            if self.calls >= rules.max_calls {
                return Err("model call budget exceeded".into());
            }
            self.calls += 1;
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
            spawn: None,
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
    fn reject_ambiguous_identities_and_unknown_policy_fields() {
        for ids in [vec![], vec!["a", "a"], vec!["a", "  "]] {
            let names = ids.into_iter().map(str::to_owned).collect();
            assert!(Bus::new(names, fixture().policy, Vec::new()).is_err());
        }
        let policy = serde_json::json!({
            "boards": ["research"], "max_sends": 2, "max_recipients": 1,
            "max_chars": 12, "max_read": 2, "max_send": 1
        });
        assert!(serde_json::from_value::<Policy>(policy).is_err());
        let forged = serde_json::json!({"sender":"a","message":"hello","board":"research"});
        assert!(serde_json::from_value::<Send>(forged).is_err());
    }

    #[test]
    fn log_failure_does_not_publish_or_consume_budget() {
        // A fixed, empty buffer fails on the first write.
        let mut bus =
            Bus::new(vec!["a".into(), "b".into()], fixture().policy, &mut [][..]).unwrap();
        let public = Send {
            board: Some("research".into()),
            recipient_ids: None,
            ..private(&[])
        };
        for body in [private(&["b"]), public] {
            assert!(bus.send("a", body).is_err());
        }
        assert!(bus.read("b", None, 0).unwrap().is_empty());
        assert!(bus.read("b", Some("research"), 0).unwrap().is_empty());
        assert_eq!(bus.sent, vec![0, 0]);
        assert!(bus.log.is_empty());
    }

    #[test]
    fn unicode_limit_and_multiline_json_log_round_trip() {
        let mut bus = fixture();
        let text = "🧵".repeat(10) + "\nλ";
        let mut msg = private(&["b"]);
        msg.message = text.clone() + "!";
        assert!(bus.send("a", msg).is_err());
        let mut msg = private(&["b"]);
        msg.message = text.clone();
        let saved = serde_json::to_value(bus.send("a", msg).unwrap()).unwrap();
        let log = String::from_utf8(bus.writer).unwrap();
        assert_eq!(log.lines().count(), 1);
        assert_eq!(saved["id"], 1);
        assert_eq!(saved["message"], text);
        assert_eq!(
            saved,
            serde_json::from_str::<serde_json::Value>(&log).unwrap()
        );
    }

    #[test]
    fn inbox_cursor_uses_global_ids_and_keeps_the_newest_window() {
        let mut bus = fixture();
        bus.send("a", private(&["d"])).unwrap();
        bus.send("a", private(&["b"])).unwrap();
        bus.send("b", private(&["d"])).unwrap();
        bus.send("c", private(&["a"])).unwrap();
        bus.send("c", private(&["d"])).unwrap();
        let ids = |after| {
            bus.read("d", None, after)
                .unwrap()
                .iter()
                .map(|m| m.id)
                .collect::<Vec<_>>()
        };
        assert_eq!(ids(0), [3, 5]);
        assert_eq!(ids(3), [5]);
        assert_eq!(ids(4), [5]);
        assert!(ids(5).is_empty());
        assert!(ids(usize::MAX).is_empty());
        assert_eq!(ids(0), [3, 5]);
    }

    #[test]
    fn specialists_inherit_only_their_parent_link_and_a_bounded_call_budget() {
        assert!(fixture().spawn("a").is_err());
        let policy = serde_json::from_value(serde_json::json!({
            "boards": [], "max_sends": 5, "max_recipients": 1, "max_chars": 20, "max_read": 4,
            "access": {
                "user": {"direct":["lead"], "read":[], "post":[]},
                "lead": {"direct":[], "read":[], "post":[], "model":"large"}
            },
            "spawn": {
                "root":"lead", "model":"small", "max_agents":4, "max_children":2,
                "max_depth":2, "max_calls":2,
                "first":{"direct":true, "down_board":false, "up_board":true},
                "nested":{"direct":false, "down_board":true, "up_board":true}
            }
        }))
        .unwrap();
        let mut bus = Bus::new(vec!["user".into(), "lead".into()], policy, Vec::new()).unwrap();
        assert!(bus.spawn("user").is_err());
        let a = bus.spawn("lead").unwrap();
        let b = bus.spawn("lead").unwrap();
        assert!(bus.spawn("lead").is_err());
        assert!(bus.send(&a, private(&[&b])).is_err());
        assert!(bus.send(&a, private(&["user"])).is_err());
        bus.send(&a, private(&["lead"])).unwrap();
        let c = bus.spawn(&a).unwrap();
        assert_eq!(c, "specialist-00003");
        assert!(bus.spawn(&b).is_err());
        bus.policy.spawn.as_mut().unwrap().max_agents = 5;
        assert!(bus.spawn(&c).is_err());
        assert!(bus.send(&c, private(&[&a])).is_err());
        let mut post = private(&[]);
        post.recipient_ids = None;
        post.board = Some("branch-00003".into());
        bus.send(&c, post).unwrap();
        assert_eq!(bus.read(&a, Some("branch-00003"), 0).unwrap().len(), 1);
        assert!(bus.read(&b, Some("branch-00003"), 0).is_err());
        assert!(bus.read("lead", Some("branch-00003"), 0).is_err());
        assert!(bus.inference_index(&c, Some("large")).is_err());
        assert_eq!(bus.inference_index(&c, Some("small")).unwrap(), 4);
        assert!(bus.inference_index("lead", Some("large")).is_ok());
        assert!(bus.inference_index(&a, Some("small")).is_err());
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
