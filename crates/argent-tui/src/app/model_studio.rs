use std::collections::HashMap;

use serde::{Deserialize, Serialize};

pub const STUDIO_ROLES: [&str; 5] = ["main", "coder", "researcher", "reviewer", "critic"];
pub const STUDIO_ROLE_LABELS: [&str; 5] = [
    "Main / Orchestrator",
    "Coder",
    "Researcher",
    "Reviewer",
    "Critic",
];

pub const CONTEXT_PRESETS: [usize; 7] = [0, 8192, 16384, 32768, 65536, 131072, 200000];

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ModelSlotConfig {
    #[serde(default)]
    pub provider: String,
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub context_window: usize,
    #[serde(default)]
    pub thinking: String,
    #[serde(default)]
    pub tier_override: String,
}

#[derive(Debug, Clone, Deserialize)]
struct StudioStatePayload {
    #[serde(default)]
    orchestrator_enabled: bool,
    #[serde(default)]
    providers: Vec<String>,
    #[serde(default)]
    thinking_levels: Vec<String>,
    #[serde(default)]
    tier_overrides: Vec<String>,
    #[serde(default)]
    main: ModelSlotConfig,
    #[serde(default)]
    roles: HashMap<String, ModelSlotConfig>,
    #[serde(default)]
    models: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
struct StudioApplyPayload<'a> {
    orchestrator_enabled: bool,
    main: &'a ModelSlotConfig,
    roles: HashMap<&'a str, &'a ModelSlotConfig>,
}

#[derive(Debug, Clone)]
pub struct ModelStudioData {
    pub orchestrator_enabled: bool,
    pub providers: Vec<String>,
    pub thinking_levels: Vec<String>,
    pub tier_overrides: Vec<String>,
    /// 0 = Main, 1 = Coder, 2 = Researcher, 3 = Reviewer, 4 = Critic
    pub slots: [ModelSlotConfig; 5],
    pub models_cache: HashMap<String, Vec<String>>,
    pub slot_idx: usize,
    /// 0=Provider, 1=Model, 2=Context, 3=Thinking, 4=Tier (Main only), 5=Orchestrator (Main only)
    pub field_idx: usize,
    pub model_filter: String,
    pub model_idx: usize,
    pub status_note: String,
}

impl ModelStudioData {
    pub fn from_json(raw: &str) -> Result<Self, String> {
        let parsed: StudioStatePayload =
            serde_json::from_str(raw).map_err(|e| format!("JSON parse error: {e}"))?;
        let mut models_cache = HashMap::new();
        if !parsed.main.provider.is_empty() && !parsed.models.is_empty() {
            models_cache.insert(parsed.main.provider.clone(), parsed.models);
        }
        let get_role = |name: &str| parsed.roles.get(name).cloned().unwrap_or_default();
        let slots = [
            parsed.main,
            get_role("coder"),
            get_role("researcher"),
            get_role("reviewer"),
            get_role("critic"),
        ];
        let mut studio = Self {
            orchestrator_enabled: parsed.orchestrator_enabled,
            providers: parsed.providers,
            thinking_levels: parsed.thinking_levels,
            tier_overrides: parsed.tier_overrides,
            slots,
            models_cache,
            slot_idx: 0,
            field_idx: 1,
            model_filter: String::new(),
            model_idx: 0,
            status_note: String::new(),
        };
        studio.sync_model_cursor();
        Ok(studio)
    }

    pub fn to_apply_json(&self) -> String {
        let mut roles = HashMap::new();
        for i in 1..STUDIO_ROLES.len() {
            roles.insert(STUDIO_ROLES[i], &self.slots[i]);
        }
        let payload = StudioApplyPayload {
            orchestrator_enabled: self.orchestrator_enabled,
            main: &self.slots[0],
            roles,
        };
        serde_json::to_string(&payload).unwrap_or_else(|_| "{}".to_string())
    }

    pub fn is_main(&self) -> bool {
        self.slot_idx == 0
    }

    pub fn max_field(&self) -> usize {
        if self.is_main() { 5 } else { 3 }
    }

    pub fn current_slot(&self) -> &ModelSlotConfig {
        &self.slots[self.slot_idx]
    }

    pub fn current_slot_mut(&mut self) -> &mut ModelSlotConfig {
        &mut self.slots[self.slot_idx]
    }

    pub fn effective_provider(&self) -> String {
        let p = self.slots[self.slot_idx].provider.trim();
        if p.is_empty() {
            self.slots[0].provider.clone()
        } else {
            p.to_string()
        }
    }

    pub fn available_models(&self) -> Vec<String> {
        let prov = self.effective_provider();
        let cached = self.models_cache.get(&prov).cloned().unwrap_or_default();
        let f = self.model_filter.trim().to_lowercase();
        let mut out: Vec<String> = if f.is_empty() {
            cached
        } else {
            cached
                .into_iter()
                .filter(|m| m.to_lowercase().contains(&f))
                .collect()
        };
        if !self.is_main() && (f.is_empty() || "inherit".contains(&f)) {
            out.insert(0, "<inherit>".to_string());
        }
        out
    }

    pub fn sync_model_cursor(&mut self) {
        let cur = self.slots[self.slot_idx].model.clone();
        let list = self.available_models();
        if cur.is_empty() && !self.is_main() {
            self.model_idx = 0;
        } else if let Some(pos) = list.iter().position(|m| m == &cur) {
            self.model_idx = pos;
        } else {
            self.model_idx = 0;
        }
    }

    pub fn select_slot(&mut self, idx: usize) {
        self.slot_idx = idx % STUDIO_ROLES.len();
        if self.field_idx > self.max_field() {
            self.field_idx = self.max_field();
        }
        self.model_filter.clear();
        self.sync_model_cursor();
    }

    pub fn next_slot(&mut self) {
        self.select_slot((self.slot_idx + 1) % STUDIO_ROLES.len());
    }

    pub fn prev_slot(&mut self) {
        self.select_slot((self.slot_idx + STUDIO_ROLES.len() - 1) % STUDIO_ROLES.len());
    }

    pub fn move_field(&mut self, delta: isize) {
        let max_f = self.max_field() as isize;
        let next = (self.field_idx as isize + delta).clamp(0, max_f);
        self.field_idx = next as usize;
    }

    pub fn cycle_field(&mut self, delta: isize) -> Option<String> {
        match self.field_idx {
            0 => {
                // Provider
                let mut opts: Vec<String> = Vec::new();
                if !self.is_main() {
                    opts.push(String::new());
                }
                opts.extend(self.providers.iter().cloned());
                if opts.is_empty() {
                    return None;
                }
                let cur = self.slots[self.slot_idx].provider.clone();
                let pos = opts.iter().position(|p| p == &cur).unwrap_or(0) as isize;
                let next_idx = (pos + delta).rem_euclid(opts.len() as isize) as usize;
                let next_prov = opts[next_idx].clone();
                self.slots[self.slot_idx].provider = next_prov.clone();
                if !self.is_main() && next_prov.is_empty() {
                    self.slots[self.slot_idx].model.clear();
                }
                self.model_filter.clear();
                let eff = self.effective_provider();
                if !self.models_cache.contains_key(&eff) {
                    return Some(eff);
                }
                self.sync_model_cursor();
                None
            }
            1 => {
                // Model from list
                let list = self.available_models();
                if list.is_empty() {
                    return None;
                }
                let pos = (self.model_idx as isize + delta).rem_euclid(list.len() as isize) as usize;
                self.model_idx = pos;
                let picked = list[pos].clone();
                self.slots[self.slot_idx].model = if picked == "<inherit>" {
                    String::new()
                } else {
                    picked
                };
                None
            }
            2 => {
                // Context window
                let presets: &[usize] = if self.is_main() {
                    &CONTEXT_PRESETS[1..]
                } else {
                    &CONTEXT_PRESETS
                };
                let cur = self.slots[self.slot_idx].context_window;
                let pos = presets.iter().position(|&c| c == cur).unwrap_or(0) as isize;
                let next_idx = (pos + delta).rem_euclid(presets.len() as isize) as usize;
                self.slots[self.slot_idx].context_window = presets[next_idx];
                None
            }
            3 => {
                // Thinking
                let mut opts: Vec<String> = Vec::new();
                if !self.is_main() {
                    opts.push(String::new());
                }
                opts.extend(self.thinking_levels.iter().cloned());
                if opts.is_empty() {
                    return None;
                }
                let cur = self.slots[self.slot_idx].thinking.clone();
                let pos = opts.iter().position(|t| t == &cur).unwrap_or(0) as isize;
                let next_idx = (pos + delta).rem_euclid(opts.len() as isize) as usize;
                self.slots[self.slot_idx].thinking = opts[next_idx].clone();
                None
            }
            4 if self.is_main() => {
                // Tier override
                if self.tier_overrides.is_empty() {
                    return None;
                }
                let cur = if self.slots[0].tier_override.is_empty() {
                    "auto".to_string()
                } else {
                    self.slots[0].tier_override.clone()
                };
                let pos = self.tier_overrides.iter().position(|t| t == &cur).unwrap_or(0) as isize;
                let next_idx = (pos + delta).rem_euclid(self.tier_overrides.len() as isize) as usize;
                self.slots[0].tier_override = self.tier_overrides[next_idx].clone();
                None
            }
            5 if self.is_main() => {
                self.orchestrator_enabled = !self.orchestrator_enabled;
                None
            }
            _ => None,
        }
    }

    pub fn apply_inherit_all_preset(&mut self) {
        for i in 1..self.slots.len() {
            self.slots[i] = ModelSlotConfig::default();
        }
        self.status_note = "Пресет: все роли наследуют Main".to_string();
        self.sync_model_cursor();
    }
}

pub const THINKING_MODES: [&str; 3] = ["auto", "on", "off"];
pub const THINKING_EFFORTS: [&str; 5] = ["auto", "low", "medium", "high", "xhigh"];
pub const THINKING_BUDGETS: [usize; 6] = [0, 1024, 4096, 8192, 16384, 32768];
pub const THINKING_DISPLAY_MODES: [&str; 2] = ["summary", "full"];
pub const COMPACTION_THINKING_LEVELS: [&str; 4] = ["off", "low", "medium", "high"];
pub const MCP_DEFAULT_EFFORTS: [&str; 5] = ["inherit", "off", "low", "medium", "high"];
pub const MCP_MAX_TURNS: [usize; 5] = [10, 20, 30, 50, 100];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThinkingStudioData {
    #[serde(default = "default_auto")]
    pub thinking_mode: String,
    #[serde(default = "default_auto")]
    pub reasoning_effort: String,
    #[serde(default)]
    pub thinking_budget: usize,
    #[serde(default)]
    pub thinking_rethink: bool,
    #[serde(default = "default_summary")]
    pub thinking_display_mode: String,
    #[serde(default = "default_true")]
    pub strip_reasoning: bool,
    #[serde(default)]
    pub compaction_thinking_auto: bool,
    #[serde(default = "default_low")]
    pub compaction_thinking_level: String,
    #[serde(default = "default_true")]
    pub mcp_server_allow_edit: bool,
    #[serde(default = "default_high")]
    pub mcp_server_max_effort: String,
    #[serde(default = "default_inherit")]
    pub mcp_server_default_effort: String,
    #[serde(default = "default_mcp_turns")]
    pub mcp_server_max_turns: usize,
    #[serde(skip)]
    pub field_idx: usize,
}

fn default_auto() -> String {
    "auto".to_string()
}

fn default_low() -> String {
    "low".to_string()
}

fn default_high() -> String {
    "high".to_string()
}

fn default_inherit() -> String {
    "inherit".to_string()
}

fn default_mcp_turns() -> usize {
    20
}

fn default_summary() -> String {
    "summary".to_string()
}

fn default_true() -> bool {
    true
}

impl ThinkingStudioData {
    pub fn from_json(raw: &str) -> Result<Self, String> {
        serde_json::from_str::<Self>(raw).map_err(|e| format!("JSON parse error: {e}"))
    }

    pub fn to_apply_json(&self) -> String {
        serde_json::to_string(self).unwrap_or_else(|_| "{}".to_string())
    }

    pub fn move_field(&mut self, delta: isize) {
        self.field_idx = (self.field_idx as isize + delta).clamp(0, 11) as usize;
    }

    pub fn cycle_field(&mut self, delta: isize) {
        match self.field_idx {
            0 => {
                let pos = THINKING_MODES.iter().position(|&m| m == self.thinking_mode).unwrap_or(0) as isize;
                let idx = (pos + delta).rem_euclid(THINKING_MODES.len() as isize) as usize;
                self.thinking_mode = THINKING_MODES[idx].to_string();
            }
            1 => {
                let pos = THINKING_EFFORTS.iter().position(|&m| m == self.reasoning_effort).unwrap_or(0) as isize;
                let idx = (pos + delta).rem_euclid(THINKING_EFFORTS.len() as isize) as usize;
                self.reasoning_effort = THINKING_EFFORTS[idx].to_string();
            }
            2 => {
                let pos = THINKING_BUDGETS.iter().position(|&b| b == self.thinking_budget).unwrap_or(0) as isize;
                let idx = (pos + delta).rem_euclid(THINKING_BUDGETS.len() as isize) as usize;
                self.thinking_budget = THINKING_BUDGETS[idx];
            }
            3 => self.thinking_rethink = !self.thinking_rethink,
            4 => {
                let pos = THINKING_DISPLAY_MODES.iter().position(|&m| m == self.thinking_display_mode).unwrap_or(0) as isize;
                let idx = (pos + delta).rem_euclid(THINKING_DISPLAY_MODES.len() as isize) as usize;
                self.thinking_display_mode = THINKING_DISPLAY_MODES[idx].to_string();
            }
            5 => self.strip_reasoning = !self.strip_reasoning,
            6 => self.compaction_thinking_auto = !self.compaction_thinking_auto,
            7 => {
                let pos = COMPACTION_THINKING_LEVELS
                    .iter()
                    .position(|&m| m == self.compaction_thinking_level)
                    .unwrap_or(1) as isize;
                let idx = (pos + delta).rem_euclid(COMPACTION_THINKING_LEVELS.len() as isize) as usize;
                self.compaction_thinking_level = COMPACTION_THINKING_LEVELS[idx].to_string();
            }
            8 => self.mcp_server_allow_edit = !self.mcp_server_allow_edit,
            9 => {
                let pos = COMPACTION_THINKING_LEVELS
                    .iter()
                    .position(|&m| m == self.mcp_server_max_effort)
                    .unwrap_or(3) as isize;
                let idx = (pos + delta).rem_euclid(COMPACTION_THINKING_LEVELS.len() as isize) as usize;
                self.mcp_server_max_effort = COMPACTION_THINKING_LEVELS[idx].to_string();
            }
            10 => {
                let pos = MCP_DEFAULT_EFFORTS
                    .iter()
                    .position(|&m| m == self.mcp_server_default_effort)
                    .unwrap_or(0) as isize;
                let idx = (pos + delta).rem_euclid(MCP_DEFAULT_EFFORTS.len() as isize) as usize;
                self.mcp_server_default_effort = MCP_DEFAULT_EFFORTS[idx].to_string();
            }
            _ => {
                let pos = MCP_MAX_TURNS
                    .iter()
                    .position(|&t| t == self.mcp_server_max_turns)
                    .unwrap_or(1) as isize;
                let idx = (pos + delta).rem_euclid(MCP_MAX_TURNS.len() as isize) as usize;
                self.mcp_server_max_turns = MCP_MAX_TURNS[idx];
            }
        }
    }
}
