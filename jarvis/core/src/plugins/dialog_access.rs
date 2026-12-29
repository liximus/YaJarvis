//! Разрешение плагину первым начать разговор. Хранится отдельно от настроек самого плагина.
use super::{Host, Manifest, Runtime};
use serde::Deserialize;
use serde_json::{Value, json};
use std::sync::{Arc, Weak};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// Максимальное время одного захвата голосовых команд плагином.
pub(crate) const MAX_CAPTURE_SECS: u64 = 300;
const CAPTURE_REPLY_TIMEOUT: Duration = Duration::from_secs(4);

/// Временный приоритет голосовых команд для активного сценария плагина.
#[derive(Clone, Debug)]
pub(crate) struct CaptureLease {
    pub plugin: String,
    pub id: String,
    pub expires: Instant,
}

/// Дополнительные возможности одного разговора с инструкциями плагина.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PromptOptions {
    pub memory: bool,
    pub tools: bool,
}

impl PromptOptions {
    /// Отсутствие или nil сохраняет прежний изолированный режим.
    pub fn parse(value: Option<&Value>) -> Result<Self, ()> {
        match value {
            None | Some(Value::Null) => Ok(Self::default()),
            Some(value @ Value::Object(_)) => serde_json::from_value(value.clone()).map_err(|_| ()),
            _ => Err(()),
        }
    }
}

/// Голосовая сессия может подключаться дольше, чем обновляется плагин.
/// Разрешения проверяем и перед отправкой уже накопленного звука.
#[derive(Clone)]
pub(crate) struct PromptAccess {
    host: Weak<Host>,
    plugin: String,
    options: PromptOptions,
    closed: Arc<AtomicBool>,
}

impl PromptAccess {
    pub(crate) fn new(host: &Arc<Host>, plugin: &str, options: PromptOptions) -> Self {
        Self { host: Arc::downgrade(host), plugin: plugin.into(), options, closed: Arc::default() }
    }

    pub(crate) fn options(&self) -> PromptOptions { self.options }
    pub(crate) fn plugin(&self) -> &str { &self.plugin }

    /// Запрос инструмента может пережить голосовую сессию.
    pub(crate) fn close(&self) { self.closed.store(true, Ordering::SeqCst); }

    pub(crate) fn revoked(&self) -> bool {
        self.closed.load(Ordering::SeqCst)
            || !self.host.upgrade().is_some_and(|host| host.dialog_prompt_options_allowed(&self.plugin, self.options))
    }
}

/// Провайдер может вернуть в ошибке отклонённые инструкции. Для диагностики
/// оставляем тип ошибки и рекомендацию, но не текст ответа сервера.
pub(crate) fn provider_message(
    access: Option<&PromptAccess>, failure: &mut crate::voice_error::VoiceFailure, raw: &str,
) -> String {
    if access.is_none() { return raw.to_owned(); }
    failure.detail = format!("Голосовой движок вернул ошибку ({})", failure.code());
    failure.detail.clone()
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub allowed: bool,
}

fn has(m: &Manifest, right: &str) -> bool { m.permissions.iter().any(|p| p == right) }

/// Плагин сам говорит первую фразу и слушает ответ (`dialog.start`).
fn declared(m: &Manifest) -> bool {
    (m.kind == "lua" || (m.kind == "rust" && m.api == 2)) && has(m, "dialog.start")
}

/// Плагин включает микрофон после своего объявления (`dialog.listen`).
fn listen_declared(m: &Manifest) -> bool {
    m.kind == "rust" && m.api == 2 && has(m, "dialog") && has(m, "dialog.listen")
}

fn prompt_declared(m: &Manifest) -> bool {
    declared(m) && m.permissions.iter().any(|p| p == "dialog.prompt")
}

/// Плагин может временно перехватывать голосовые команды во время своего сценария.
fn capture_declared(m: &Manifest) -> bool {
    (m.kind == "lua" || (m.kind == "rust" && m.api == 2))
        && has(m, "dialog.capture")
        && has(m, "commands")
}

impl Host {
    /// Проверяем и право в манифесте, и согласие владельца колонки.
    pub fn dialog_start_allowed(&self, id: &str) -> bool {
        let g = self.inner.lock().unwrap();
        g.plugins.get(id).is_some_and(|p| declared(&p.manifest))
            && g.state.get(id).is_some_and(|s| s.enabled && !s.removed && s.dialog_start_allowed)
    }

    /// То же согласие для `dialog.listen`: для хозяина колонки это одно и то же — плагин начинает разговор сам.
    pub fn dialog_listen_allowed(&self, id: &str) -> bool {
        let g = self.inner.lock().unwrap();
        g.plugins.get(id).is_some_and(|p| listen_declared(&p.manifest))
            && g.state.get(id).is_some_and(|s| s.enabled && !s.removed && s.dialog_start_allowed)
    }

    pub fn set_dialog_start_allowed(&self, id: &str, allowed: bool) -> Result<(), String> {
        let mut g = self.inner.lock().unwrap();
        let plugin = g.plugins.get(id).ok_or("Плагин удалён")?;
        let mut state = g.state.get(id).cloned().ok_or("Нет состояния плагина")?;
        if allowed && (!(declared(&plugin.manifest) || listen_declared(&plugin.manifest)) || !state.enabled || state.removed) {
            return Err("Включите плагин с разрешением dialog.start или dialog.listen".into());
        }
        state.dialog_start_allowed = allowed;
        if !allowed {
            state.dialog_memory_allowed = false;
            state.dialog_tools_allowed = false;
        }
        self.save_voice_access(&mut g, id, state)
    }

    /// Отдельное согласие на инструкции для голосового разговора.
    #[cfg(test)]
    pub fn dialog_prompt_allowed(&self, id: &str) -> bool {
        self.dialog_prompt_options_allowed(id, PromptOptions::default())
    }

    /// Проверяем все запрошенные возможности вместе с родительскими правами.
    pub fn dialog_prompt_options_allowed(&self, id: &str, options: PromptOptions) -> bool {
        let g = self.inner.lock().unwrap();
        let Some(plugin) = g.plugins.get(id) else { return false };
        let Some(state) = g.state.get(id) else { return false };
        prompt_declared(&plugin.manifest) && state.enabled && !state.removed
            && state.dialog_start_allowed && state.dialog_prompt_allowed
            && (!options.memory || (has(&plugin.manifest, "dialog.memory") && state.dialog_memory_allowed))
            && (!options.tools || (has(&plugin.manifest, "dialog.tools") && state.dialog_tools_allowed))
    }

    pub fn set_dialog_memory_allowed(&self, id: &str, allowed: bool) -> Result<(), String> {
        self.set_dialog_extra_allowed(id, allowed, true)
    }

    pub fn set_dialog_tools_allowed(&self, id: &str, allowed: bool) -> Result<(), String> {
        self.set_dialog_extra_allowed(id, allowed, false)
    }

    fn set_dialog_extra_allowed(&self, id: &str, allowed: bool, memory: bool) -> Result<(), String> {
        let mut g = self.inner.lock().unwrap();
        let plugin = g.plugins.get(id).ok_or("Плагин удалён")?;
        let mut state = g.state.get(id).cloned().ok_or("Нет состояния плагина")?;
        let right = if memory { "dialog.memory" } else { "dialog.tools" };
        if allowed && (!prompt_declared(&plugin.manifest) || !has(&plugin.manifest, right)
            || !state.enabled || state.removed || !state.dialog_start_allowed || !state.dialog_prompt_allowed)
        {
            return Err("Разрешите плагину начать разговор и задать его стиль".into());
        }
        if memory { state.dialog_memory_allowed = allowed; } else { state.dialog_tools_allowed = allowed; }
        self.save_voice_access(&mut g, id, state)
    }

    pub fn set_dialog_prompt_allowed(&self, id: &str, allowed: bool) -> Result<(), String> {
        let mut g = self.inner.lock().unwrap();
        let plugin = g.plugins.get(id).ok_or("Плагин удалён")?;
        let mut state = g.state.get(id).cloned().ok_or("Нет состояния плагина")?;
        if allowed && (!prompt_declared(&plugin.manifest) || !state.enabled || state.removed) {
            return Err("Включите плагин с разрешениями dialog.start и dialog.prompt".into());
        }
        state.dialog_prompt_allowed = allowed;
        if !allowed {
            state.dialog_memory_allowed = false;
            state.dialog_tools_allowed = false;
        }
        self.save_voice_access(&mut g, id, state)
    }

    /// Отдельное согласие владельца на временный приоритет голосовых команд (`dialog.capture`).
    pub fn dialog_capture_allowed(&self, id: &str) -> bool {
        let g = self.inner.lock().unwrap();
        g.plugins.get(id).is_some_and(|p| capture_declared(&p.manifest))
            && g.state.get(id).is_some_and(|s| s.enabled && !s.removed && s.dialog_capture_allowed)
    }

    pub fn set_dialog_capture_allowed(&self, id: &str, allowed: bool) -> Result<(), String> {
        let mut g = self.inner.lock().unwrap();
        let plugin = g.plugins.get(id).ok_or("Плагин удалён")?;
        let mut state = g.state.get(id).cloned().ok_or("Нет состояния плагина")?;
        if allowed && (!capture_declared(&plugin.manifest) || !state.enabled || state.removed) {
            return Err("Включите плагин с разрешениями dialog.capture и commands".into());
        }
        state.dialog_capture_allowed = allowed;
        let res = self.save_voice_access(&mut g, id, state);
        drop(g);
        if res.is_ok() && !allowed {
            self.clear_capture_for(id);
        }
        res
    }

    /// Снять активный захват, если он принадлежит указанному плагину (при остановке, удалении или отзыве права).
    pub fn clear_capture_for(&self, plugin: &str) {
        let mut slot = self.capture.lock().unwrap();
        if slot.as_ref().is_some_and(|lease| lease.plugin == plugin) {
            *slot = None;
        }
    }

    /// Запросить временный приоритет голосовых команд на `timeout_s` секунд (1..=300).
    pub fn dialog_capture(&self, plugin: &str, id: &str, timeout_s: u64) -> Result<bool, String> {
        if id.is_empty() || id.len() > 160 || id.chars().any(char::is_control) {
            return Err("Нужен идентификатор захвата до 160 символов".into());
        }
        if timeout_s == 0 || timeout_s > MAX_CAPTURE_SECS {
            return Err(format!("timeout_s должен быть от 1 до {MAX_CAPTURE_SECS} секунд"));
        }
        if !self.dialog_capture_allowed(plugin) {
            return Ok(false);
        }
        let now = Instant::now();
        let mut slot = self.capture.lock().unwrap();
        if let Some(current) = slot.as_ref() {
            let alive = now < current.expires && self.capture_owner_alive(&current.plugin);
            if alive && current.plugin != plugin {
                return Ok(false);
            }
        }
        *slot = Some(CaptureLease {
            plugin: plugin.into(),
            id: id.into(),
            expires: now + Duration::from_secs(timeout_s),
        });
        Ok(true)
    }

    /// Освободить захват (идемпотентно). Если передан `id`, снимает только совпадающий захват.
    pub fn dialog_release(&self, plugin: &str, id: Option<&str>) -> bool {
        let mut slot = self.capture.lock().unwrap();
        if let Some(current) = slot.as_ref()
            && current.plugin == plugin
            && id.is_none_or(|wanted| current.id == wanted)
        {
            *slot = None;
        }
        true
    }

    fn capture_owner_alive(&self, plugin: &str) -> bool {
        let g = self.inner.lock().unwrap();
        g.plugins.get(plugin).is_some_and(|p| {
            capture_declared(&p.manifest) && p.rt.as_ref().is_some_and(Runtime::running)
        }) && g.state.get(plugin).is_some_and(|s| s.enabled && !s.removed && s.dialog_capture_allowed)
    }

    fn active_capture_target(&self) -> Option<(String, String, Runtime)> {
        let lease = {
            let mut slot = self.capture.lock().unwrap();
            let current = slot.as_ref()?.clone();
            if Instant::now() >= current.expires {
                *slot = None;
                return None;
            }
            current
        };
        let rt = {
            let g = self.inner.lock().unwrap();
            let valid = g.state.get(&lease.plugin)
                .is_some_and(|s| s.enabled && !s.removed && s.dialog_capture_allowed);
            if !valid {
                None
            } else {
                g.plugins.get(&lease.plugin)
                    .filter(|p| capture_declared(&p.manifest))
                    .and_then(|p| p.rt.as_ref().filter(|rt| rt.running()).cloned())
            }
        };
        match rt {
            Some(owner) => Some((lease.plugin, lease.id, owner)),
            None => {
                self.clear_capture_for(&lease.plugin);
                None
            }
        }
    }

    /// Передать фразу плагину с активным захватом (после системного «стоп», до обычной маршрутизации).
    /// При `declined`, таймауте или ошибке плагина возвращает `None`, чтобы команда пошла дальше как обычно.
    pub async fn voice_captured_command(&self, text: &str, profile: &str) -> Option<(String, String)> {
        let (plugin, capture_id, owner) = self.active_capture_target()?;
        let normalized = crate::fastcmd::norm_text(text);
        let req = json!({
            "source": "assistant",
            "capture_id": capture_id,
            "text": normalized,
            "profile": profile,
        });
        match owner.request("voice.command", req, CAPTURE_REPLY_TIMEOUT).await {
            Ok(v) if v["status"] == "declined" => None,
            Ok(v) if v["status"] == "handled" || v["status"] == "failed" => {
                let fallback = if v["status"] == "handled" { "Выполнено" } else { "Команда не выполнена" };
                Some((plugin, v["answer"].as_str().unwrap_or(fallback).chars().take(250).collect()))
            }
            Ok(_) => None,
            Err(err) => {
                log::warn!("плагин {plugin}: захват команд не ответил вовремя или с ошибкой ({err})");
                None
            }
        }
    }
}

#[cfg(test)]
mod listen_tests {
    use super::*;

    #[test]
    fn only_rpc_plugins_with_both_rights_may_ask_to_listen() {
        let plugin = |kind: &str, api, rights: &[&str]| Manifest {
            kind: kind.into(), api, permissions: rights.iter().map(|r| r.to_string()).collect(), ..Default::default()
        };
        assert!(listen_declared(&plugin("rust", 2, &["dialog", "dialog.listen"])));
        assert!(!listen_declared(&plugin("rust", 2, &["dialog.listen"])));
        assert!(!listen_declared(&plugin("rust", 2, &["dialog", "say"])));
        assert!(!listen_declared(&plugin("rust", 1, &["dialog", "dialog.listen"])));
        assert!(!listen_declared(&plugin("lua", 0, &["dialog", "dialog.listen"])));
        // Право слушать не даёт права говорить от первого лица и наоборот.
        assert!(!declared(&plugin("rust", 2, &["dialog", "dialog.listen"])));
        assert!(!listen_declared(&plugin("rust", 2, &["dialog.start"])));
    }
}

#[cfg(all(test, feature = "lua"))]
mod tests {
    use super::*;
    use crate::plugins::Hooks;
    use serde_json::json;

    #[tokio::test]
    async fn consent_is_explicit_persisted_and_revocable() {
        let dir = std::env::temp_dir().join(format!("dialog-access-{}", crate::settings::rand_hex(8)));
        let path = dir.join("plugins").join("talker");
        std::fs::create_dir_all(&path).unwrap();
        std::fs::write(path.join("plugin.json"), json!({
            "id": "talker", "name": "talker", "kind": "lua", "category": "fun",
            "main": "main.lua", "permissions": ["dialog.start", "dialog.prompt", "dialog.memory", "dialog.tools"]
        }).to_string()).unwrap();
        std::fs::write(path.join("main.lua"), "return {}").unwrap();
        let plain = dir.join("plugins").join("plain");
        std::fs::create_dir_all(&plain).unwrap();
        std::fs::write(plain.join("plugin.json"), json!({
            "id": "plain", "name": "plain", "kind": "lua", "category": "fun", "main": "main.lua"
        }).to_string()).unwrap();
        std::fs::write(plain.join("main.lua"), "return {}").unwrap();
        let host = Host::new(dir.clone(), Hooks::default());
        host.load().await;
        let access = PromptAccess::new(&host, "talker", PromptOptions::default());
        assert!(access.revoked());
        assert!(!host.dialog_start_allowed("talker"));
        assert!(!host.dialog_prompt_allowed("talker"));
        assert!(!host.dialog_start_allowed("missing"));
        assert!(!host.dialog_start_allowed("plain"));
        assert!(host.set_dialog_start_allowed("plain", true).is_err());
        assert!(host.set_dialog_prompt_allowed("plain", true).is_err());
        assert!(host.set_dialog_memory_allowed("plain", true).is_err());
        assert!(host.set_dialog_tools_allowed("plain", true).is_err());
        assert!(host.set_dialog_memory_allowed("talker", true).is_err());
        assert!(host.set_dialog_tools_allowed("talker", true).is_err());
        assert!(host.set_dialog_start_allowed("missing", true).is_err());
        host.set_dialog_start_allowed("talker", true).unwrap();
        host.set_dialog_prompt_allowed("talker", true).unwrap();
        assert!(!access.revoked());
        assert!(host.dialog_start_allowed("talker"));
        assert!(host.dialog_prompt_allowed("talker"));
        let memory = PromptOptions { memory: true, tools: false };
        let tools = PromptOptions { memory: false, tools: true };
        let both = PromptOptions { memory: true, tools: true };
        let memory_access = PromptAccess::new(&host, "talker", memory);
        let tools_access = PromptAccess::new(&host, "talker", tools);
        assert!(memory_access.revoked() && tools_access.revoked());
        host.set_dialog_memory_allowed("talker", true).unwrap();
        assert!(!memory_access.revoked() && tools_access.revoked());
        assert!(!host.dialog_prompt_options_allowed("talker", both));
        host.set_dialog_tools_allowed("talker", true).unwrap();
        assert!(!tools_access.revoked() && host.dialog_prompt_options_allowed("talker", both));
        assert_eq!(memory_access.options(), memory);
        assert_eq!(memory_access.plugin(), "talker");
        let old_session = PromptAccess::new(&host, "talker", both);
        let pending = old_session.clone();
        old_session.close();
        assert!(pending.revoked() && !tools_access.revoked());
        host.set_dialog_memory_allowed("talker", false).unwrap();
        assert!(memory_access.revoked() && !tools_access.revoked());
        host.set_dialog_memory_allowed("talker", true).unwrap();
        host.set_enabled("talker", false).await.unwrap();
        assert!(access.revoked());
        assert!(!host.dialog_start_allowed("talker"));
        assert!(!host.dialog_prompt_allowed("talker"));
        host.set_enabled("talker", true).await.unwrap();
        assert!(host.dialog_start_allowed("talker"));
        assert!(host.dialog_prompt_allowed("talker"));
        host.stop("talker").await;
        host.stop("plain").await;
        drop(host);

        let host = Host::new(dir.clone(), Hooks::default());
        host.load().await;
        assert!(host.dialog_start_allowed("talker"));
        assert!(host.dialog_prompt_allowed("talker"));
        assert!(host.dialog_prompt_options_allowed("talker", both));
        host.set_dialog_start_allowed("talker", false).unwrap();
        assert!(!host.dialog_prompt_allowed("talker"));
        host.set_dialog_start_allowed("talker", true).unwrap();
        assert!(host.dialog_prompt_allowed("talker")); // старое согласие на стиль сохраняется
        assert!(!host.dialog_prompt_options_allowed("talker", memory));
        assert!(!host.dialog_prompt_options_allowed("talker", tools));
        host.set_dialog_memory_allowed("talker", true).unwrap();
        host.set_dialog_tools_allowed("talker", true).unwrap();
        host.set_dialog_prompt_allowed("talker", false).unwrap();
        host.set_dialog_prompt_allowed("talker", true).unwrap();
        assert!(!host.dialog_prompt_options_allowed("talker", memory));
        assert!(!host.dialog_prompt_options_allowed("talker", tools));
        host.set_dialog_start_allowed("talker", false).unwrap();
        assert!(!host.dialog_start_allowed("talker"));
        assert!(!host.dialog_prompt_allowed("talker"));
        host.stop("talker").await;
        host.stop("plain").await;
        drop(host);

        let host = Host::new(dir.clone(), Hooks::default());
        host.load().await;
        assert!(!host.dialog_start_allowed("talker"));
        host.uninstall("talker").await.unwrap();
        host.uninstall("plain").await.unwrap();
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn capture_routes_handled_declined_and_cleans_up_on_revoke_or_stop() {
        let dir = std::env::temp_dir().join(format!("dialog-capture-{}", crate::settings::rand_hex(8)));
        for (id, body) in [
            ("game", r#"return {
                voice_command=function(req)
                    if req.text == "который час" then return {status="declined"} end
                    return {status="handled", answer=(req.capture_id or "") .. ":" .. (req.profile or "") .. ":" .. req.text}
                end
            }"#),
            ("rival", r#"return {
                voice_command=function(req) return {status="handled", answer="rival"} end
            }"#),
        ] {
            let path = dir.join("plugins").join(id);
            std::fs::create_dir_all(&path).unwrap();
            std::fs::write(path.join("plugin.json"), json!({
                "id": id, "name": id, "kind": "lua", "category": "fun",
                "main": "main.lua", "permissions": ["commands", "dialog.capture"]
            }).to_string()).unwrap();
            std::fs::write(path.join("main.lua"), body).unwrap();
        }
        let host = Host::new(dir.clone(), Hooks::default());
        host.load().await;

        // По умолчанию выключено.
        assert!(!host.dialog_capture_allowed("game"));
        assert_eq!(host.dialog_capture("game", "c1", 30), Ok(false));
        assert!(host.voice_captured_command("сделай ход", "p2").await.is_none());

        // Включаем согласие для обоих плагинов.
        host.set_dialog_capture_allowed("game", true).unwrap();
        host.set_dialog_capture_allowed("rival", true).unwrap();
        assert!(host.dialog_capture_allowed("game"));
        assert_eq!(host.dialog_capture("game", "c1", 30), Ok(true));
        // Другой плагин не может перехватить активный захват.
        assert_eq!(host.dialog_capture("rival", "r1", 30), Ok(false));
        // Своя команда обрабатывается, посторонняя — declined (идёт дальше).
        assert_eq!(
            host.voice_captured_command("Сделай ход", "p2").await,
            Some(("game".into(), "c1:p2:сделай ход".into()))
        );
        assert!(host.voice_captured_command("который час", "p2").await.is_none());
        // Несовпадающий id не сбрасывает чужой/активный захват.
        host.dialog_release("game", Some("wrong"));
        assert!(host.voice_captured_command("ход два", "p1").await.is_some());
        // Совпадающий id снимает захват, после чего rival может взять свой.
        host.dialog_release("game", Some("c1"));
        assert!(host.voice_captured_command("ход три", "p1").await.is_none());
        assert_eq!(host.dialog_capture("rival", "r1", 30), Ok(true));
        assert_eq!(host.voice_captured_command("привет", "p1").await, Some(("rival".into(), "rival".into())));

        // Отзыв разрешения немедленно сбрасывает захват.
        host.set_dialog_capture_allowed("rival", false).unwrap();
        assert!(host.voice_captured_command("привет", "p1").await.is_none());

        // Отключение плагина сбрасывает активный захват.
        assert_eq!(host.dialog_capture("game", "c2", 30), Ok(true));
        host.set_enabled("game", false).await.unwrap();
        assert!(host.voice_captured_command("ход четыре", "p1").await.is_none());

        // Валидация границ timeout_s и id.
        host.set_enabled("game", true).await.unwrap();
        assert!(host.dialog_capture("game", "", 30).is_err());
        assert!(host.dialog_capture("game", "c3", 0).is_err());
        assert!(host.dialog_capture("game", "c3", MAX_CAPTURE_SECS + 1).is_err());

        host.uninstall("game").await.unwrap();
        host.uninstall("rival").await.unwrap();
        std::fs::remove_dir_all(dir).unwrap();
    }
}
