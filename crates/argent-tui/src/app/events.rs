use crate::events::ArgentEvent;
use crate::stream::StreamState;
use super::*;

impl App {
    pub fn handle_event(&mut self, event: ArgentEvent) {
        self.handle_event_at(event, Instant::now());
    }

    /// `handle_event` for an event that reached the sink at `at`: the generation
    /// speed is timed by that, not by when the loop got round to the event.
    pub fn handle_event_at(&mut self, event: ArgentEvent, at: Instant) {
        match &event {
            ArgentEvent::Content(text) | ArgentEvent::Thinking(text) | ArgentEvent::Rethink(text) => {
                self.speed.feed(text, at);
            }
            ArgentEvent::ToolGenerating { delta, .. } => self.speed.feed(delta, at),
            ArgentEvent::Usage { completion: Some(n), .. } => self.speed.settle(*n),
            // A request is over before its tool runs, and before the turn ends: a
            // count that never came must not be matched with the next request's text.
            ArgentEvent::ToolStart { .. } | ArgentEvent::Error { .. } | ArgentEvent::Done => {
                self.speed.end_request();
            }
            _ => {}
        }
        let blocks_before = self.collapsible_blocks().len();
        self.dirty.set(true);
        // New output follows the newest line: the empty space under it closes. A state
        // refresh is not output — it must not pull a reader back to the bottom once a
        // second, which is what made the transcript seem to jump on its own.
        if !matches!(event, ArgentEvent::UiStyle(_) | ArgentEvent::State(_)) {
            self.overscroll = 0;
        }
        match event {
            ArgentEvent::Content(delta) => {
                self.begin_turn_if_idle();
                self.is_busy = true;
                self.is_command_in_flight = false;
                self.reject_streak = 0;
                let mut restart_phase = false;
                let mut reset_live_thought = false;
                if let Some(MessageItem::Assistant {
                    content,
                    is_streaming_content,
                    is_streaming_thinking,
                    thinking_expanded,
                    thinking_start,
                    thinking_duration,
                    stream,
                    ..
                }) = self.messages.last_mut()
                {
                    if *is_streaming_thinking {
                        *is_streaming_thinking = false;
                        // The answer has begun, so the thought that produced it is
                        // finished: fold it. (While it streamed it was shown live;
                        // the block opens again on a click.)
                        *thinking_expanded = false;
                        reset_live_thought = true;
                        if let Some(start) = thinking_start {
                            *thinking_duration = Some(start.elapsed().as_secs_f64());
                        }
                    }
                    if !*is_streaming_content {
                        restart_phase = true;
                    }
                    *is_streaming_content = true;
                    content.push_str(&delta);
                    stream.advance(content);
                } else {
                    restart_phase = true;
                    let mut item = MessageItem::assistant(delta, "");
                    if let MessageItem::Assistant { content, is_streaming_content, stream, .. } = &mut item {
                        *is_streaming_content = true;
                        stream.advance(content);
                    }
                    self.messages.push(item);
                }
                if reset_live_thought {
                    self.live_thought_scroll = 0;
                    self.live_thought_max.set(0);
                    self.live_thought_folded = false;
                }
                if restart_phase {
                    self.phase_started = Instant::now();
                }
            }
            ArgentEvent::ContentReplace(full_text) => {
                self.is_command_in_flight = false;
                if let Some(MessageItem::Assistant { content, stream, .. }) = self.messages.last_mut() {
                    *content = full_text;
                    stream.replace(content);
                } else {
                    let mut item = MessageItem::assistant(full_text, "");
                    if let MessageItem::Assistant { content, is_streaming_content, stream, .. } = &mut item {
                        *is_streaming_content = true;
                        stream.replace(content);
                    }
                    self.messages.push(item);
                }
            }
            ArgentEvent::Thinking(delta) => {
                self.begin_turn_if_idle();
                self.is_busy = true;
                self.is_command_in_flight = false;
                self.reject_streak = 0;
                // Reasoning is shown live while it streams and folds the moment it
                // ends (see `finish_streams`), so a block never starts expanded.
                // Reasoning that resumes after the answer already started is a
                // NEW reasoning block, exactly as the REPL prints it.
                let reuse = matches!(
                    self.messages.last(),
                    Some(MessageItem::Assistant { content, .. }) if content.is_empty()
                );
                let mut restart_phase = true;
                if reuse {
                    if let Some(MessageItem::Assistant {
                        thinking,
                        is_streaming_thinking,
                        thinking_start,
                        ..
                    }) = self.messages.last_mut()
                    {
                        restart_phase = !*is_streaming_thinking;
                        *is_streaming_thinking = true;
                        if thinking_start.is_none() {
                            *thinking_start = Some(Instant::now());
                        }
                        thinking.push_str(&delta);
                    }
                } else {
                    self.finish_streams();
                    self.live_thought_scroll = 0;
                    self.live_thought_max.set(0);
                    self.live_thought_folded = false;
                    self.messages.push(MessageItem::Assistant {
                        content: String::new(),
                        thinking: delta,
                        thinking_expanded: false,
                        is_streaming_thinking: true,
                        is_streaming_content: false,
                        thinking_duration: None,
                        thinking_start: Some(Instant::now()),
                        stream: StreamState::default(),
                    });
                }
                if restart_phase {
                    self.phase_started = Instant::now();
                }
            }
            ArgentEvent::Rethink(delta) => {
                self.begin_turn_if_idle();
                self.is_busy = true;
                self.is_command_in_flight = false;
                self.reject_streak = 0;
                if let Some(MessageItem::Rethink { text, is_streaming: true, .. }) = self.messages.last_mut() {
                    text.push_str(&delta);
                } else {
                    self.finish_streams();
                    self.live_thought_scroll = 0;
                    self.live_thought_max.set(0);
                    self.live_thought_folded = false;
                    self.messages.push(MessageItem::Rethink {
                        text: delta,
                        expanded: false,
                        is_streaming: true,
                        duration: None,
                        start: Some(Instant::now()),
                    });
                    self.phase_started = Instant::now();
                }
            }
            ArgentEvent::ToolStart { name, args } => {
                self.begin_turn_if_idle();
                self.is_busy = true;
                self.is_command_in_flight = false;
                self.reject_streak = 0;
                self.drop_messages(|item| matches!(item, MessageItem::ToolGenerating { name: n, .. } if n == &name));
                self.interactive_running = if App::is_interactive_tool(&name) {
                    Some(name.clone())
                } else {
                    None
                };
                self.finish_streams();
                self.phase_started = Instant::now();
                self.messages.push(MessageItem::Tool {
                    name,
                    args,
                    result: None,
                    duration_secs: None,
                    expanded: false,
                    is_running: true,
                });
            }
            ArgentEvent::ToolEnd { name, result, duration_secs } => {
                if self.interactive_running.as_deref() == Some(name.as_str()) {
                    self.interactive_running = None;
                }
                // The live stream and the finished card are the same text: `run_command`
                // prints while it runs (the bridge forwards each chunk as `output`) and
                // the call arrives again as `tool_end` with the whole result. Keeping
                // both showed the output twice — three tables, then a card saying
                // "13 строк" underneath them (seen in a screenshot).
                self.absorb_streamed_output(&name, &result);
                for item in self.messages.iter_mut().rev() {
                    if let MessageItem::Tool { name: t_name, result: t_res, duration_secs: t_dur, is_running, .. } = item {
                        if *is_running && t_name == &name {
                            *is_running = false;
                            *t_res = Some(result.clone());
                            *t_dur = duration_secs;
                            break;
                        }
                    }
                }
                self.phase_started = Instant::now();
            }
            ArgentEvent::ApprovalRequest { id, action, destructive, grant_key, prompt } => {
                let initial_selected = if prompt.as_ref().map_or(destructive, |p| p.confirm) { 1 } else { 0 };
                self.active_approval = Some(ApprovalData {
                    id,
                    action,
                    destructive,
                    grant_key,
                    prompt,
                    selected: initial_selected,
                });
            }
            ArgentEvent::Checkpoint { sha, label } => {
                self.push_static(MessageItem::Checkpoint { sha, label });
            }
            ArgentEvent::Rewound { text, detail } => self.apply_rewind(&text, &detail),
            ArgentEvent::History { items, replace } => self.apply_history(items, replace),
            ArgentEvent::Diff { file, diff } => {
                self.push_static(MessageItem::Diff { file, diff, expanded: false });
            }
            ArgentEvent::ToolGenerating { name, bytes, delta } => {
                // Update the existing card in place so the counter does not emit a
                // new row for every streamed token.
                let mut updated = false;
                for item in self.messages.iter_mut().rev() {
                    if let MessageItem::ToolGenerating { name: n, bytes: b, text } = item {
                        if *n == name {
                            *b = (*b).max(bytes);
                            text.push_str(&delta);
                            updated = true;
                            break;
                        }
                    }
                }
                if !updated {
                    self.begin_turn_if_idle();
                    self.finish_streams();
                    self.phase_started = Instant::now();
                    self.messages.push(MessageItem::ToolGenerating { name, bytes, text: delta });
                }
            }
            ArgentEvent::Notice(text) => {
                self.push_static(MessageItem::Notice(text));
            }
            ArgentEvent::Output(text) => self.push_output(text),
            ArgentEvent::System(text) => {
                self.push_static(MessageItem::System(text));
            }
            ArgentEvent::Banner(version) => {
                self.messages.push(MessageItem::Banner(version));
            }
            ArgentEvent::Error { text, hint } => {
                self.drop_messages(|item| matches!(item, MessageItem::ToolGenerating { .. }));
                // The hint travels inside the item: the REPL's own error block
                // prints it under the message, so a separate row would repeat it.
                self.push_static(MessageItem::Error { text, hint });
            }
            ArgentEvent::Usage { tokens, max, percent, .. } => {
                // A provider's count of generated tokens says nothing about how full
                // the context is: only a report that carries those numbers moves the
                // gauge (otherwise every finished request blanked it until the next
                // state refresh).
                if tokens > 0 || max > 0 {
                    self.status.ctx_tokens = tokens;
                    if max > 0 {
                        self.status.ctx_max = max;
                        self.status.ctx_percent = percent;
                    }
                }
            }
            ArgentEvent::SelectRequest {
                id,
                title,
                options,
                default_value,
                multi,
                initial_checked,
            } => {
                self.active_select = Some(SelectModalData::new_full(
                    id,
                    title,
                    options,
                    default_value,
                    multi,
                    initial_checked,
                ));
            }
            ArgentEvent::TurnSnapshot {
                total_s,
                tool_calls,
                prompt_tokens,
                completion_tokens,
                cached_tokens,
                cost,
                ctx_tokens,
                ctx_max,
                ctx_percent,
                lines,
                context_line,
                compaction,
                ..
            } => {
                let summary = compact_snapshot_line(
                    total_s,
                    prompt_tokens,
                    completion_tokens,
                    cached_tokens,
                    cost,
                    ctx_tokens,
                    ctx_max,
                    ctx_percent,
                    tool_calls,
                    compaction.as_deref(),
                );
                if self.status.snapshot_mode == "off" && lines.is_empty() {
                    // Nothing to show and no bridge text to defer to.
                } else if !lines.is_empty() {
                    self.messages.push(MessageItem::Snapshot {
                        lines,
                        context_line,
                        summary,
                        expanded: false,
                    });
                } else {
                    // No bridge-built text (an older bridge): the same compact line,
                    // in the REPL's markup.
                    let mut out = vec![format!("  [dim]┄ {summary}[/dim]")];
                    if let Some(p) = ctx_percent {
                        if p > 85.0 {
                            out.push(format!(
                                "  [bold yellow]▲ Контекст заполнен на {p:.0}% — рекомендуется /clear или /compact[/bold yellow]"
                            ));
                        }
                    }
                    self.messages.push(MessageItem::Snapshot {
                        lines: out,
                        context_line,
                        summary,
                        expanded: false,
                    });
                }
            }
            ArgentEvent::Exit => {
                self.should_quit = true;
            }
            ArgentEvent::UiStyle(name) => {
                if let Some(style) = crate::theme::UiStyle::parse(&name) {
                    // Blocks are cached per width; their look depends on the style.
                    if self.ui.set_style(style) {
                        self.view_cache.borrow_mut().clear();
                    }
                    self.dirty.set(true);
                }
            }
            ArgentEvent::TurnStart => {
                // The bridge started a turn. A user prompt already set this, but
                // vibe's auto-turn and a fired watch start outside the TUI: without
                // this arm `is_busy` stayed false, so Ctrl+C armed the exit instead
                // of stopping the model, and the queue could start on top of it.
                self.begin_turn_if_idle();
                self.is_busy = true;
                self.is_cancelling = false;
                self.is_command_in_flight = false;
                self.reject_streak = 0;
            }
            ArgentEvent::Done => {
                self.is_busy = false;
                self.is_command_in_flight = false;
                self.is_cancelling = false;
                self.turn_started = None;
                self.drop_messages(|item| matches!(item, MessageItem::ToolGenerating { .. }));
                self.finish_streams();
                for item in self.messages.iter_mut().rev() {
                    if let MessageItem::Tool { is_running, result, .. } = item {
                        if *is_running {
                            *is_running = false;
                            if result.is_none() {
                                *result = Some("завершено".to_string());
                            }
                        }
                    }
                }
                // The answer is in: the work that produced it folds into one line, so the
                // chat reads as what was asked and what was answered.
                self.fold_finished_turn();
            }
            ArgentEvent::Cancelling => {
                // Stay busy: the turn is still unwinding. Only the label changes.
                // A `Cancelling` that arrives after `Done` has no turn left to
                // unwind, so it must NOT re-busy the UI — the queue would stall
                // forever with no worker left to send the clearing `Done`.
                self.is_cancelling = self.is_busy;
            }
            ArgentEvent::State(map) => {
                // Numbers for the toolbar only: no turn state, no scrolling.
                self.update_status(map);
            }
        }
        if self.auto_scroll {
            self.scroll_offset = 0;
        }
        // A newly arrived collapsible block takes the selection while the user
        // has not chosen one themselves, so Tab always hits the latest reply.
        if !self.focus_pinned && self.collapsible_blocks().len() > blocks_before {
            self.focus_idx = None;
        }
    }

    /// Put a prompt back at the FRONT of the queue after the bridge refused to
    /// start it, and drop the `User` bubble we optimistically added for it.
    pub fn requeue_rejected_message(&mut self, prompt: String) {
        self.reject_streak = self.reject_streak.saturating_add(1);
        if let Some(MessageItem::User(u)) = self.messages.last() {
            if *u == prompt {
                self.pop_message();
            }
        }
        self.is_busy = false;
        self.is_command_in_flight = false;
        self.turn_started = None;
        if self.reject_streak >= MAX_TURN_REJECTS {
            // Dropping the prompt instead of requeueing it is what stops the
            // retry loop; the user is told why rather than left with a queue
            // that silently stops moving.
            self.reject_streak = 0;
            self.message_queue.retain(|m| m.text != prompt);
            self.messages.push(MessageItem::Error {
                text: format!("Не удалось начать запрос: {prompt}"),
                hint: Some(format!(
                    "Мост отклонил его {MAX_TURN_REJECTS} раза подряд. \
                     Проверьте провайдера, лимиты и авторизацию."
                )),
            });
            return;
        }
        self.message_queue.insert(0, QueuedMessage::plain(prompt));
    }

    /// Take the next queued prompt, or `None` if a turn is still in flight.
    ///
    /// The busy check lives here rather than only at the call site so that a
    /// cancelled-but-unwinding turn (which stays `is_busy`) can never have the
    /// next message started on top of it.
    pub fn pop_next_queued_message(&mut self) -> Option<String> {
        if self.is_busy {
            return None;
        }
        // A message whose condition has not come true is not "next": it waits.
        if let Some(idx) = self.message_queue.iter().position(|m| m.is_ready()) {
            let next_text = self.drop_queued(idx).unwrap_or_default();
            self.messages.push(MessageItem::User(next_text.clone()));
            self.is_command_in_flight = next_text.starts_with('/') || next_text.starts_with('!');
            self.is_busy = true;
            self.begin_turn_if_idle();
            Some(next_text)
        } else {
            None
        }
    }

    pub fn toggle_last_reasoning(&mut self) {
        let mut toggle_live = false;
        for item in self.messages.iter_mut().rev() {
            match item {
                MessageItem::Assistant { is_streaming_thinking: true, .. }
                | MessageItem::Rethink { is_streaming: true, .. } => {
                    toggle_live = true;
                    break;
                }
                MessageItem::Assistant { thinking_expanded, thinking, .. } if !thinking.is_empty() => {
                    *thinking_expanded = !*thinking_expanded;
                    break;
                }
                MessageItem::Rethink { expanded, text, .. } if !text.is_empty() => {
                    *expanded = !*expanded;
                    break;
                }
                _ => {}
            }
        }
        if toggle_live {
            self.live_thought_folded = !self.live_thought_folded;
        }
    }

    pub fn toggle_last_tool(&mut self) {
        for item in self.messages.iter_mut().rev() {
            if let MessageItem::Tool { expanded, .. } = item {
                *expanded = !*expanded;
                break;
            }
        }
    }

    // ── collapsible-block focus (Ctrl+N / Ctrl+P, then Tab) ─────────────────

    /// Indices into `messages` of every collapsible block, oldest first: an
    /// assistant reasoning accordion or a tool card.
    pub fn collapsible_blocks(&self) -> Vec<usize> {
        self.messages
            .iter()
            .enumerate()
            .filter(|(_, m)| match m {
                MessageItem::Assistant { thinking, .. } => !thinking.is_empty(),
                MessageItem::Rethink { text, .. } => !text.is_empty(),
                MessageItem::Tool { .. } => true,
                _ => false,
            })
            .map(|(i, _)| i)
            .collect()
    }

    /// True when `idx` is the block the user is currently working with.
    pub fn is_focused_block(&self, idx: usize) -> bool {
        self.focus_idx == Some(idx)
    }

    /// Re-anchor the selection, defaulting to the newest block.
    pub(super) fn sync_focus(&mut self) {
        let blocks = self.collapsible_blocks();
        if blocks.is_empty() {
            self.focus_idx = None;
            return;
        }
        self.focus_idx = match self.focus_idx {
            Some(i) if blocks.contains(&i) => Some(i),
            _ => blocks.last().copied(),
        };
    }

    pub(super) fn move_block_focus(&mut self, delta: isize) -> bool {
        let blocks = self.collapsible_blocks();
        if blocks.is_empty() {
            self.focus_idx = None;
            return false;
        }
        let cur = self.focus_idx.and_then(|i| blocks.iter().position(|&b| b == i));
        let len = blocks.len() as isize;
        let next = match cur {
            // No selection yet: enter from whichever end the user came from.
            None => {
                if delta >= 0 {
                    blocks.len() - 1
                } else {
                    0
                }
            }
            Some(p) => (((p as isize) + delta).rem_euclid(len)) as usize,
        };
        self.focus_idx = Some(blocks[next]);
        self.focus_pinned = true;
        true
    }

    pub fn focus_next_block(&mut self) -> bool {
        self.move_block_focus(1)
    }

    pub fn focus_prev_block(&mut self) -> bool {
        self.move_block_focus(-1)
    }

    /// Expand or collapse the focused block. Returns false when there is
    /// nothing collapsible to act on.
    pub fn toggle_focused_block(&mut self) -> bool {
        self.sync_focus();
        let Some(i) = self.focus_idx else { return false };
        let mut toggle_live = false;
        let toggled = match &mut self.messages[i] {
            MessageItem::Assistant {
                is_streaming_thinking: true,
                ..
            }
            | MessageItem::Rethink {
                is_streaming: true,
                ..
            } => {
                toggle_live = true;
                true
            }
            MessageItem::Assistant {
                thinking,
                thinking_expanded,
                ..
            } if !thinking.is_empty() => {
                *thinking_expanded = !*thinking_expanded;
                true
            }
            MessageItem::Tool { expanded, .. } => {
                *expanded = !*expanded;
                true
            }
            MessageItem::Rethink { expanded, text, .. } if !text.is_empty() => {
                *expanded = !*expanded;
                true
            }
            _ => false,
        };
        if toggle_live {
            self.live_thought_folded = !self.live_thought_folded;
        }
        toggled
    }

    /// Expand or collapse every reasoning block at once.
    pub fn toggle_all_reasoning(&mut self, expand: bool) -> usize {
        let mut n = 0usize;
        for m in self.messages.iter_mut() {
            if let MessageItem::Assistant {
                thinking,
                thinking_expanded,
                ..
            } = m
            {
                if !thinking.is_empty() {
                    *thinking_expanded = expand;
                    n += 1;
                }
            }
        }
        n
    }

    /// Open or close every tool card at once, Rethink blocks with them.
    ///
    /// There are three levels of folding in this view — thinkings, cards, and the turn
    /// itself — and each had its own way to open one by one. A person who wants the raw
    /// chain of steps should not have to click forty times to get it.
    pub fn expand_all_cards(&mut self, expand: bool) -> usize {
        let mut n = 0usize;
        for m in self.messages.iter_mut() {
            match m {
                MessageItem::Tool { expanded, .. } | MessageItem::Rethink { expanded, .. } => {
                    *expanded = expand;
                    n += 1;
                }
                _ => {}
            }
        }
        n
    }
}
