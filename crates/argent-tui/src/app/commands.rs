use super::*;

impl App {
    pub fn handle_local_command(&mut self, prompt: &str) -> Submit {
        let trimmed = prompt.trim();
        let mut parts = trimmed.splitn(2, char::is_whitespace);
        let cmd = parts.next().unwrap_or("");
        let rest = parts.next().unwrap_or("").trim();

        // A new chat must look new. The Python handler resets the agent's messages,
        // but it cannot remove the blocks this frontend drew: without this the old
        // transcript stayed on screen under the "history cleared" notice.
        if matches!(cmd, "/clear" | "/reset" | "/new") {
            self.clear_conversation();
            return Submit::Dispatch;
        }

        // The switch for the fold: on by default, because a chat that reads as question and
        // answer is what the person has to scroll through; off while working on Argent
        // itself, where the raw chain of steps is the thing being read.
        if cmd == "/compact-view" || cmd == "/fold" {
            match rest.split_whitespace().next().unwrap_or("").to_lowercase().as_str() {
                "off" | "0" | "выкл" => {
                    self.compact_view = false;
                    self.fold_clear();
                    self.messages.push(MessageItem::Notice(
                        "Сворачивание выключено: каждый шаг виден.".into()));
                }
                "on" | "1" | "вкл" => {
                    self.compact_view = true;
                    self.fold_finished_turn();
                    self.messages.push(MessageItem::Notice(
                        "Сворачивание включено: работа хода уходит в одну строку после ответа.".into()));
                }
                "all" | "всё" | "все" => {
                    self.compact_view = true;
                    self.fold_finished_turn();
                    self.fold_open = self.fold_groups.keys().copied().collect();
                    self.toggle_all_reasoning(true);
                    self.expand_all_cards(true);
                    self.messages.push(MessageItem::Notice(
                        "Развёрнуто всё: мысли, карточки инструментов и работа ходов.".into()));
                }
                "none" | "nothing" | "ничего" => {
                    self.fold_open.clear();
                    self.toggle_all_reasoning(false);
                    self.expand_all_cards(false);
                    self.messages.push(MessageItem::Notice(
                        "Свёрнуто всё: мысли, карточки инструментов и работа ходов.".into()));
                }
                _ => {
                    let state = if self.compact_view { "включено" } else { "выключено" };
                    self.messages.push(MessageItem::Notice(format!(
                        "Сворачивание {state}. Использование: /compact-view on|off|all|none")));
                }
            }
            self.auto_scroll = true;
            self.dirty.set(true);
            return Submit::Handled;
        }

        if !matches!(cmd, "/queue" | "/qmsg") {
            return Submit::Dispatch;
        }

        let sub = rest.split_whitespace().next().unwrap_or("").to_lowercase();
        let arg = strip_first_word(rest);
        let len = self.message_queue.len();

        match sub.as_str() {
            "" | "list" | "ls" | "show" => {
                if len == 0 {
                    self.messages.push(MessageItem::Notice("\u{041e}\u{0447}\u{0435}\u{0440}\u{0435}\u{0434}\u{044c} \u{0441}\u{043e}\u{043e}\u{0431}\u{0449}\u{0435}\u{043d}\u{0438}\u{0439} \u{043f}\u{0443}\u{0441}\u{0442}\u{0430}".into()));
                } else {
                    let items: Vec<String> = self
                        .message_queue
                        .iter()
                        .enumerate()
                        .map(|(i, m)| {
                            let badge = m.badge().map(|b| format!("  {b}")).unwrap_or_default();
                            format!("  {}. {}{}", i + 1, queue_preview(&m.text), badge)
                        })
                        .collect();
                    self.messages.push(MessageItem::Notice(format!(
                        "\u{041e}\u{0447}\u{0435}\u{0440}\u{0435}\u{0434}\u{044c} \u{0441}\u{043e}\u{043e}\u{0431}\u{0449}\u{0435}\u{043d}\u{0438}\u{0439} ({len}):\n{}",
                        items.join("\n")
                    )));
                }
            }
            "clear" | "clean" | "reset" => {
                self.message_queue.clear();
                self.queue_edit = None;
                self.queue_scroll = 0;
                self.messages.push(MessageItem::Notice(format!(
                    "\u{041e}\u{0447}\u{0435}\u{0440}\u{0435}\u{0434}\u{044c} \u{043e}\u{0447}\u{0438}\u{0449}\u{0435}\u{043d}\u{0430} ({len})"
                )));
            }
            "rm" | "remove" | "del" | "pop" => {
                match arg.trim().parse::<usize>() {
                    Ok(v) if v >= 1 && v <= len => {
                        let text = self.drop_queued(v - 1).unwrap_or_default();
                        self.messages.push(MessageItem::Notice(format!(
                            "\u{0423}\u{0434}\u{0430}\u{043b}\u{0435}\u{043d}\u{043e} \u{0438}\u{0437} \u{043e}\u{0447}\u{0435}\u{0440}\u{0435}\u{0434}\u{0438}: {}",
                            queue_preview(&text)
                        )));
                    }
                    _ => self.messages.push(MessageItem::Error { text: format!(
                        "\u{0423}\u{043a}\u{0430}\u{0436}\u{0438}\u{0442}\u{0435} \u{043d}\u{043e}\u{043c}\u{0435}\u{0440} \u{043e}\u{0442} 1 \u{0434}\u{043e} {len}: /queue rm <\u{2116}>"
                    ), hint: None }),
                }
            }
            "now" | "send" | "сейчас" => {
                match arg.trim().parse::<usize>() {
                    Ok(v) if v >= 1 && v <= len => {
                        let text = self.promote_queued(v - 1).unwrap_or_default();
                        self.messages.push(MessageItem::Notice(format!(
                            "Отправлю сейчас: {} · текущий ход останавливается",
                            queue_preview(&text)
                        )));
                    }
                    _ => self.messages.push(MessageItem::Error {
                        text: format!("Укажите номер от 1 до {len}: /queue now <№>"),
                        hint: None,
                    }),
                }
            }
            "edit" | "change" => {
                let mut it = arg.trim().splitn(2, char::is_whitespace);
                let idx = it.next().unwrap_or("").parse::<usize>();
                let new_text = it.next().unwrap_or("").trim().to_string();
                match idx {
                    Ok(v) if v >= 1 && v <= len && !new_text.is_empty() => {
                        self.message_queue[v - 1].text = new_text;
                        self.messages.push(MessageItem::Notice(format!(
                            "\u{041e}\u{0431}\u{043d}\u{043e}\u{0432}\u{043b}\u{0435}\u{043d}\u{043e} \u{0441}\u{043e}\u{043e}\u{0431}\u{0449}\u{0435}\u{043d}\u{0438}\u{0435} {v} \u{0432} \u{043e}\u{0447}\u{0435}\u{0440}\u{0435}\u{0434}\u{0438}"
                        )));
                    }
                    _ => self.messages.push(MessageItem::Error { text: 
                        "\u{0424}\u{043e}\u{0440}\u{043c}\u{0430}\u{0442}: /queue edit <\u{2116}> <\u{043d}\u{043e}\u{0432}\u{044b}\u{0439} \u{0442}\u{0435}\u{043a}\u{0441}\u{0442}>".into(), hint: None }),
                }
            }
            "add" | "push" => {
                let text = arg.trim();
                if text.is_empty() {
                    self.messages.push(MessageItem::Error { text: 
                        "\u{0424}\u{043e}\u{0440}\u{043c}\u{0430}\u{0442}: /queue add <\u{0442}\u{0435}\u{043a}\u{0441}\u{0442}>".into(), hint: None });
                } else {
                    self.message_queue.push(QueuedMessage::plain(text));
                    self.messages.push(MessageItem::Notice(format!(
                        "Добавлено в очередь (всего: {})",
                        self.message_queue.len()
                    )));
                }
            }
            "in" | "after" | "через" => {
                let mut it = arg.splitn(2, char::is_whitespace);
                let when = it.next().unwrap_or("");
                let text = it.next().unwrap_or("").trim().to_string();
                match (parse_delay(when), text.is_empty()) {
                    (Some(delay), false) => {
                        if let Some(target_at) = Instant::now().checked_add(delay) {
                            self.message_queue.push(QueuedMessage {
                                text,
                                condition: Some(QueueCondition::At(target_at)),
                            });
                            self.messages.push(MessageItem::Notice(format!(
                                "Встанет в очередь через {} (всего: {})",
                                crate::ui::fmt_step_time(delay.as_secs() as f64),
                                self.message_queue.len()
                            )));
                        } else {
                            self.messages.push(MessageItem::Error {
                                text: "Слишком большая задержка (переполнение времени)".into(),
                                hint: None,
                            });
                        }
                    }
                    _ => self.messages.push(MessageItem::Error {
                        text: "Формат: /queue in 10m <текст> (s, m, h, d; число без буквы — минуты)".into(),
                        hint: None,
                    }),
                }
            }
            "on" | "when" | "при" => {
                // "on error <текст>", "on error:timeout <текст>", "on success", "on stuck".
                let mut it = arg.splitn(2, char::is_whitespace);
                let kind_raw = it.next().unwrap_or("").to_lowercase();
                let text = it.next().unwrap_or("").trim().to_string();
                let (kind, filter) = match kind_raw.split_once(':') {
                    Some((k, f)) => {
                        let f = f.trim();
                        (k.to_string(), if f.is_empty() { None } else { Some(f.to_string()) })
                    }
                    None => (kind_raw, None),
                };
                let condition = match kind.as_str() {
                    "error" | "ошибка" | "ошибке" => QueueCondition::OnError { filter },
                    "success" | "done" | "успех" => QueueCondition::OnSuccess,
                    "stuck" | "зависло" | "зависание" => QueueCondition::OnStuck,
                    _ => {
                        self.messages.push(MessageItem::Error {
                            text: "Условия: /queue on error[:<подстрока>] <текст> · on success <текст> · on stuck <текст>".into(),
                            hint: None,
                        });
                        return Submit::Handled;
                    }
                };
                if text.is_empty() {
                    self.messages.push(MessageItem::Error {
                        text: "Формат: /queue on error <текст, который отправится>".into(),
                        hint: None,
                    });
                    return Submit::Handled;
                }
                let msg = QueuedMessage { text, condition: Some(condition) };
                let badge = msg.badge().unwrap_or_default();
                self.message_queue.push(msg);
                self.messages.push(MessageItem::Notice(format!(
                    "Встанет в очередь ({badge}; всего: {})",
                    self.message_queue.len()
                )));
            }
            _ => self.messages.push(MessageItem::Error { text: 
                "\u{041d}\u{0435}\u{0438}\u{0437}\u{0432}\u{0435}\u{0441}\u{0442}\u{043d}\u{0430}\u{044f} \u{043f}\u{043e}\u{0434}\u{043a}\u{043e}\u{043c}\u{0430}\u{043d}\u{0434}\u{0430} \u{043e}\u{0447}\u{0435}\u{0440}\u{0435}\u{0434}\u{0438}. \u{0414}\u{043e}\u{0441}\u{0442}\u{0443}\u{043f}\u{043d}\u{043e}: list | rm <\u{2116}> | now <\u{2116}> | edit <\u{2116}> <\u{0442}\u{0435}\u{043a}\u{0441}\u{0442}> | add <\u{0442}\u{0435}\u{043a}\u{0441}\u{0442}> | clear · in 10m · on error[:текст] · on success · on stuck".into(), hint: None }),
        }
        Submit::Handled
    }

    /// Record a TUI-side error (a rejected local command, not an agent error).
    pub fn push_error(&mut self, text: String) {
        self.messages.push(MessageItem::Error { text, hint: None });
    }

    /// Put the newest queued message back into the input line for editing.
    pub fn recall_last_queued(&mut self) -> bool {
        match self.message_queue.pop() {
            Some(msg) => {
                let text = msg.text;
                self.saved_draft = Some(std::mem::take(&mut self.input));
                self.input = text;
                self.cursor_pos = self.input.chars().count();
                self.check_completions();
                true
            }
            None => false,
        }
    }

    /// Put queued message `index` into the input for editing.
    ///
    /// The message stays in its slot (marked ✎) so the turn order does not change:
    /// editing the second of three must not move it to the end when Enter is
    /// pressed.
    pub fn edit_queued(&mut self, index: usize) -> bool {
        if index >= self.message_queue.len() {
            return false;
        }
        self.saved_draft = Some(std::mem::take(&mut self.input));
        self.input = self.message_queue[index].text.clone();
        self.cursor_pos = self.input.chars().count();
        self.sel_anchor = None;
        self.queue_edit = Some(index);
        self.check_completions();
        true
    }

    /// Leave the edit, putting the draft that was interrupted back in the input.
    pub fn cancel_queue_edit(&mut self) {
        if self.queue_edit.take().is_some() {
            if let Some(draft) = self.saved_draft.take() {
                self.input = draft;
                self.cursor_pos = self.input.chars().count();
                self.check_completions();
            }
        }
    }

    /// Take a message out of the queue; the edit marker follows the list.
    pub fn drop_queued(&mut self, index: usize) -> Option<String> {
        if index >= self.message_queue.len() {
            return None;
        }
        let removed = self.message_queue.remove(index);
        match self.queue_edit {
            Some(n) if n == index => {
                // The message being edited is gone: what is in the input is now a
                // new message rather than a replacement for a slot that vanished.
                self.queue_edit = None;
            }
            Some(n) if n > index => self.queue_edit = Some(n - 1),
            _ => {}
        }
        Some(removed.text)
    }

    /// Move a queued message to the front and ask for it to go out immediately.
    ///
    /// The message still leaves through the ordinary path: the loop starts the next
    /// ready prompt the moment the turn ends. So "send now" is "stop what is in the
    /// way and put this first", not a second road into the bridge — and a turn that
    /// is already unwinding cannot be interrupted twice.
    ///
    /// A condition is cleared on the way: "when this step hangs" stops meaning
    /// anything once the person asks for the message right now.
    pub fn promote_queued(&mut self, index: usize) -> Option<String> {
        if index >= self.message_queue.len() {
            return None;
        }
        let mut message = self.message_queue.remove(index);
        message.condition = None;
        let text = message.text.clone();
        self.message_queue.insert(0, message);
        // The edit marker follows the message it marks. Removing at `index` and
        // inserting at 0 shifts everything below `index` up by one.
        match self.queue_edit {
            Some(n) if n == index => self.queue_edit = Some(0),
            Some(n) if n < index => self.queue_edit = Some(n + 1),
            _ => {}
        }
        self.start_queued_now = true;
        self.dirty.set(true);
        Some(text)
    }

    pub fn submit_input(&mut self) -> Option<String> {
        let text = self.input.trim().to_string();
        if text.is_empty() {
            return None;
        }
        self.input_history.push(text.clone());
        self.history_idx = None;
        self.saved_draft = None;
        self.input.clear();
        self.cursor_pos = 0;
        self.show_completions = false;
        self.show_file_completions = false;
        self.scroll_offset = 0;
        self.overscroll = 0;
        self.auto_scroll = true;
        // A new turn starts unpinned: the block focus follows whatever arrives.
        self.focus_pinned = false;

        if self.is_busy {
            // Enqueue message while agent is active. No notice: the queue panel
            // above the prompt already shows what is waiting.
            match self.queue_edit.take() {
                Some(slot) if slot < self.message_queue.len() => {
                    // Editing in place: the slot is kept, only its text changes,
                    // and so does its condition — the wait reason survives an edit.
                    self.message_queue[slot].text = text;
                    self.saved_draft = None;
                }
                _ => {
                    self.message_queue.push(QueuedMessage::plain(text));
                }
            }
            None
        } else {
            self.messages.push(MessageItem::User(text.clone()));
            self.begin_turn_if_idle();
            Some(text)
        }
    }
}
