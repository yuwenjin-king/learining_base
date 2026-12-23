(() => {
  const STATE = {
    topics: [],
    overview: null,
    quiz: {
      sessionId: null,
      questions: [],
      index: 0,
      selected: new Set(),
      graded: null,
      answeredCount: 0,
      correctCount: 0,
      mode: "quiz",
      topic: "all",
      source: "all",
    },
    reviewItems: [],
    reviewDraft: {}, // rid -> { score, note }
    activeHistoryId: null,
  };

  const QTYPE_TEXT = {
    single: "单选",
    multi: "多选",
    tf: "判断",
  };

  const STATE_TEXT = {
    mastered: { label: "已掌握", cls: "success" },
    reviewing: { label: "巩固中", cls: "warn" },
    weak: { label: "薄弱", cls: "danger" },
    untested: { label: "未测试", cls: "neutral" },
  };

  const SOURCE_TEXT = {
    builtin: "内置",
    generated: "AI 生成",
    mixed: "混合",
    all: "全部",
  };

  const MODE_TEXT = {
    quiz: "测验",
    wrong: "错题重练",
    review: "工程复盘",
  };

  function el(tag, attrs = {}, children = []) {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v === undefined || v === null) continue;
      if (k === "class") node.className = v;
      else if (k === "text") node.textContent = v;
      else if (k.startsWith("on") && typeof v === "function") {
        node.addEventListener(k.slice(2).toLowerCase(), v);
      } else {
        node.setAttribute(k, String(v));
      }
    }
    for (const child of Array.isArray(children) ? children : [children]) {
      if (child === null || child === undefined) continue;
      node.appendChild(typeof child === "string" ? document.createTextNode(child) : child);
    }
    return node;
  }

  function showToast(msg, isError = false) {
    const box = document.getElementById("toast");
    box.textContent = msg;
    box.className = isError ? "toast error" : "toast";
    clearTimeout(showToast._timer);
    showToast._timer = setTimeout(() => box.classList.add("hidden"), 3200);
  }

  async function api(url, options = {}) {
    const resp = await fetch(url, {
      headers: { "Content-Type": "application/json" },
      ...options,
    });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      throw new Error(data.error || `请求失败 (${resp.status})`);
    }
    return data;
  }

  function switchTab(tabName) {
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.tab === tabName);
    });
    document.querySelectorAll(".tab-panel").forEach((panel) => {
      panel.classList.toggle("active", panel.id === `tab-${tabName}`);
    });
    if (tabName === "overview") loadOverview();
    if (tabName === "refresh") { loadOverview(); loadBatches(); }
    if (tabName === "history") loadHistory(STATE.activeHistoryId);
    if (tabName === "review") loadReview();
    if (tabName === "challenges") loadChallenges();
  }

  function fillTopicSelects(topics) {
    STATE.topics = topics;
    ["quiz-topic", "refresh-topic"].forEach((id) => {
      const sel = document.getElementById(id);
      const prev = sel.value || "all";
      sel.innerHTML = "";
      sel.appendChild(el("option", { value: "all", text: id === "refresh-topic" ? "全部主题均衡生成" : "全部主题" }));
      topics.forEach((t) => sel.appendChild(el("option", { value: t.key, text: t.title })));
      sel.value = prev;
    });
  }

  async function loadOverview() {
    try {
      const data = await api("/api/overview");
      STATE.overview = data;
      if (STATE.topics.length === 0) fillTopicSelects(data.topics);
      renderHeaderBadges(data);
      renderOverview(data);
      renderLLMBadge(data.llm);
    } catch (err) {
      showToast(err.message, true);
    }
  }

  function renderHeaderBadges(data) {
    const s = data.stats;
    const holder = document.getElementById("header-badges");
    holder.innerHTML = "";
    holder.append(
      el("span", { class: "badge primary", text: `AI 题 ${s.active_generated_questions}` }),
      el("span", { class: "badge neutral", text: `累计作答 ${s.total_attempts}` }),
      el("span", { class: s.wrong_count > 0 ? "badge danger" : "badge success", text: `错题 ${s.wrong_count}` }),
      el("span", { class: s.challenges_passed === s.challenges_total ? "badge success" : "badge warn", text: `挑战 ${s.challenges_passed}/${s.challenges_total}` })
    );
  }

  function renderLLMBadge(llm) {
    const holder = document.getElementById("llm-env-badge");
    if (!holder) return;
    holder.innerHTML = "";
    if (llm.configured) {
      holder.appendChild(
        el("span", {
          class: "badge success",
          text: `已检测配置: ${llm.env_source} · ${llm.model}`,
        })
      );
    } else {
      holder.appendChild(
        el("span", {
          class: "badge warn",
          text: "未检测 API Key（可设置环境变量或勾选离线模拟）",
        })
      );
    }
  }

  function renderOverview(data) {
    const s = data.stats;
    const kpi = document.getElementById("kpi-grid");
    kpi.innerHTML = "";
    const cards = [
      ["当前有效题库", `${s.builtin_questions + s.active_generated_questions}`, `内置 ${s.builtin_questions} + AI 生成 ${s.active_generated_questions}`],
      ["累计答题记录", `${s.total_attempts}`, `共完成 ${s.total_sessions} 次测验/复盘会话`],
      ["待重练错题", `${s.wrong_count}`, s.wrong_count ? s.wrong_qids.slice(0, 4).join(", ") : "错题本已清空"],
      ["复盘 / 编程挑战", `${s.review_mastered}/${s.review_total}`, `挑战通过 ${s.challenges_passed}/${s.challenges_total}`],
    ];
    cards.forEach(([label, val, sub]) => {
      kpi.appendChild(
        el("div", { class: "kpi-card" }, [
          el("div", { class: "kpi-label", text: label }),
          el("div", { class: "kpi-value", text: val }),
          el("div", { class: "kpi-sub", text: sub }),
        ])
      );
    });

    const list = document.getElementById("mastery-list");
    list.innerHTML = "";
    data.mastery.forEach((m) => {
      const st = STATE_TEXT[m.state] || STATE_TEXT.untested;
      const pct = m.mastery_rate;
      list.appendChild(
        el("div", { class: "mastery-row" }, [
          el("div", { class: "mastery-title", text: m.title }),
          el("div", { class: "progress-track" }, [
            el("div", { class: `progress-fill ${m.state}`, style: `width: ${pct}%` }),
          ]),
          el("div", {
            class: "mastery-nums",
            text: `答对 ${m.latest_correct}/${m.total_questions} · ${m.accuracy !== null ? `正确率 ${m.accuracy}%` : "未作答"}`,
          }),
          el("span", { class: `badge ${st.cls}`, text: st.label }),
        ])
      );
    });

    const advice = document.getElementById("overview-advice");
    advice.innerHTML = "";
    if (data.weak_topics.length > 0) {
      advice.append(
        el("p", { text: `建议优先复习：${data.weak_topics.join("、")}。` }),
        el("p", { class: "muted", text: "可通过“开始测验”筛选薄弱主题，或去“大模型刷题”生成针对性新题加深理解。" })
      );
    } else {
      advice.appendChild(
        el("p", { text: "当前题库全部主题已达到掌握线（≥ 85%）！建议刷新一批 AI 新题再次检验。" })
      );
    }

    const latestBox = document.getElementById("latest-session-box");
    latestBox.innerHTML = "";
    if (!data.latest_session) {
      latestBox.textContent = "暂无答题记录，点击上方“开始全量测验”开始第一次自测。";
    } else {
      const ls = data.latest_session;
      latestBox.append(
        el("div", { class: "session-top" }, [
          el("span", { text: `记录 #${ls.session_id} · ${MODE_TEXT[ls.mode] || ls.mode}` }),
          el("span", { class: "badge primary", text: `${ls.correct_count}/${ls.answered_count} (${ls.accuracy}%)` }),
        ]),
        el("div", { class: "muted", text: `${ls.started_at} · 主题: ${ls.topic} · 题源: ${SOURCE_TEXT[ls.source] || ls.source}` }),
        el("button", {
          class: "btn small",
          style: "margin-top: 10px",
          text: "查看本次逐题明细",
          onclick: () => {
            STATE.activeHistoryId = ls.session_id;
            switchTab("history");
          },
        })
      );
    }
  }

  // --- Quiz ---
  async function startQuiz(override = {}) {
    const mode = override.mode || document.getElementById("quiz-mode").value;
    const topic = override.topic || document.getElementById("quiz-topic").value;
    const source = override.source || document.getElementById("quiz-source").value;
    const limit = override.limit !== undefined ? override.limit : Number(document.getElementById("quiz-limit").value || 0);
    const shuffle = override.shuffle !== undefined ? override.shuffle : document.getElementById("quiz-shuffle").checked;

    try {
      const qData = await api(
        `/api/questions?mode=${encodeURIComponent(mode)}&topic=${encodeURIComponent(topic)}&source=${encodeURIComponent(source)}&limit=${limit}&shuffle=${shuffle}`
      );
      if (qData.questions.length === 0) {
        showToast(mode === "wrong" ? "错题本为空，太棒了！" : "当前筛选条件下没有题目。");
        return;
      }
      const sess = await api("/api/sessions/start", {
        method: "POST",
        body: JSON.stringify({ mode, topic, source: mode === "wrong" ? "mixed" : source, total_questions: qData.questions.length }),
      });

      STATE.quiz = {
        sessionId: sess.session_id,
        questions: qData.questions,
        index: 0,
        selected: new Set(),
        graded: null,
        answeredCount: 0,
        correctCount: 0,
        mode,
        topic,
        source,
      };
      document.getElementById("quiz-setup-panel").classList.add("hidden");
      document.getElementById("quiz-summary-panel").classList.add("hidden");
      document.getElementById("quiz-active-panel").classList.remove("hidden");
      renderQuizQuestion();
    } catch (err) {
      showToast(err.message, true);
    }
  }

  function renderQuizQuestion() {
    const qState = STATE.quiz;
    const panel = document.getElementById("quiz-active-panel");
    panel.innerHTML = "";
    const q = qState.questions[qState.index];
    const progressPct = ((qState.index + (qState.graded ? 1 : 0)) / qState.questions.length) * 100;

    panel.appendChild(
      el("div", { class: "quiz-meta" }, [
        el("div", { class: "btn-row" }, [
          el("span", { class: "badge neutral mono", text: q.qid }),
          el("span", { class: q.source === "generated" ? "badge primary" : "badge neutral", text: q.source === "generated" ? `AI 生成${q.model ? `: ${q.model}` : ""}` : "内置题库" }),
          el("span", { class: "badge neutral", text: q.topic_title }),
          el("span", { class: "badge warn", text: QTYPE_TEXT[q.qtype] || q.qtype }),
        ]),
        el("div", { class: "muted mono", text: `会话 #${qState.sessionId} · ${qState.index + 1}/${qState.questions.length} · 已对 ${qState.correctCount}/${qState.answeredCount}` }),
      ])
    );

    panel.appendChild(
      el("div", { class: "progress-track" }, [
        el("div", { class: "progress-fill primary", style: `width: ${progressPct}%` }),
      ])
    );

    panel.appendChild(el("div", { class: "quiz-prompt", text: q.prompt }));

    const opts = el("div", { class: "options-list" });
    Object.entries(q.options).forEach(([key, text]) => {
      let cls = "option-btn";
      if (qState.graded) {
        const isCorrectKey = qState.graded.correct_answer.includes(key);
        const isSelectedKey = qState.selected.has(key);
        if (isCorrectKey) cls += " correct";
        else if (isSelectedKey && !isCorrectKey) cls += " wrong";
      } else if (qState.selected.has(key)) {
        cls += " selected";
      }
      opts.appendChild(
        el(
          "button",
          {
            class: cls,
            disabled: qState.graded ? "disabled" : null,
            onclick: () => {
              if (qState.graded) return;
              if (q.qtype === "multi") {
                if (qState.selected.has(key)) qState.selected.delete(key);
                else qState.selected.add(key);
              } else {
                qState.selected = new Set([key]);
              }
              renderQuizQuestion();
            },
          },
          [
            el("span", { class: "option-key", text: key }),
            el("span", { text }),
          ]
        )
      );
    });
    panel.appendChild(opts);

    if (qState.graded) {
      const g = qState.graded;
      panel.appendChild(
        el("div", { class: `feedback-box ${g.is_correct ? "ok" : "err"}` }, [
          el("strong", {
            text: g.is_correct
              ? "✅ 回答正确！"
              : `❌ 回答错误（你的答案: ${g.user_answer.join("") || "空"}，正确答案: ${g.correct_answer.join("")}）`,
          }),
          el("p", { style: "margin: 8px 0 4px", text: `解析：${g.explanation}` }),
          el("div", { class: "muted", text: `参考：${g.reference}` }),
        ])
      );
    }

    const actions = el("div", { class: "form-footer" });
    actions.appendChild(
      el("button", { class: "btn", text: "结束并保存已答", onclick: finishQuiz })
    );
    if (!qState.graded) {
      actions.appendChild(
        el("button", {
          class: "btn primary",
          text: "提交本题",
          disabled: qState.selected.size === 0 ? "disabled" : null,
          onclick: submitCurrentAnswer,
        })
      );
    } else {
      const isLast = qState.index >= qState.questions.length - 1;
      actions.appendChild(
        el("button", {
          class: "btn primary",
          text: isLast ? "查看本次成绩" : "下一题",
          onclick: () => {
            if (isLast) finishQuiz();
            else {
              qState.index += 1;
              qState.selected = new Set();
              qState.graded = null;
              renderQuizQuestion();
            }
          },
        })
      );
    }
    panel.appendChild(actions);
  }

  async function submitCurrentAnswer() {
    const qState = STATE.quiz;
    const q = qState.questions[qState.index];
    try {
      const res = await api(`/api/sessions/${qState.sessionId}/answer`, {
        method: "POST",
        body: JSON.stringify({ qid: q.qid, answer: Array.from(qState.selected).sort() }),
      });
      qState.graded = res;
      qState.answeredCount = res.answered_count;
      qState.correctCount = res.correct_count;
      renderQuizQuestion();
    } catch (err) {
      showToast(err.message, true);
    }
  }

  async function finishQuiz() {
    const qState = STATE.quiz;
    try {
      const fin = await api(`/api/sessions/${qState.sessionId}/finish`, { method: "POST" });
      document.getElementById("quiz-active-panel").classList.add("hidden");
      const summary = document.getElementById("quiz-summary-panel");
      summary.innerHTML = "";
      summary.classList.remove("hidden");
      summary.append(
        el("h2", { text: `测验完成 · 记录 #${fin.session_id}` }),
        el("p", {
          class: "quiz-prompt",
          text: `得分：${fin.correct_count} / ${fin.answered_count}（正确率 ${fin.accuracy}%）`,
        }),
        el("div", { class: "btn-row" }, [
          el("button", {
            class: "btn primary",
            text: "查看逐题明细",
            onclick: () => {
              STATE.activeHistoryId = fin.session_id;
              switchTab("history");
            },
          }),
          el("button", {
            class: "btn",
            text: "再测一次",
            onclick: () => {
              summary.classList.add("hidden");
              document.getElementById("quiz-setup-panel").classList.remove("hidden");
            },
          }),
          el("button", {
            class: "btn",
            text: "返回掌握度总览",
            onclick: () => {
              summary.classList.add("hidden");
              document.getElementById("quiz-setup-panel").classList.remove("hidden");
              switchTab("overview");
            },
          }),
        ])
      );
      loadOverview();
    } catch (err) {
      showToast(err.message, true);
    }
  }

  // --- LLM Refresh ---
  async function runRefresh() {
    const btn = document.getElementById("btn-refresh-llm");
    btn.disabled = true;
    btn.textContent = "正在生成...";
    try {
      const res = await api("/api/llm/refresh", {
        method: "POST",
        body: JSON.stringify({
          topic: document.getElementById("refresh-topic").value,
          count: Number(document.getElementById("refresh-count").value || 5),
          base_url: document.getElementById("refresh-base-url").value.trim(),
          model: document.getElementById("refresh-model").value.trim(),
          api_key_env: document.getElementById("refresh-key-env").value.trim(),
          replace_active: document.getElementById("refresh-replace").checked,
          dry_run: document.getElementById("refresh-dry-run").checked,
          mock: document.getElementById("refresh-mock").checked,
        }),
      });
      const panel = document.getElementById("refresh-result-panel");
      panel.innerHTML = "";
      panel.classList.remove("hidden");
      panel.appendChild(
        el("div", { class: "panel-header" }, [
          el("div", {}, [
            el("h3", {
              text: res.dry_run
                ? `预览完成（${res.count} 题，未入库）`
                : `已入库 ${res.count} 道新题（${res.batch_id}）`,
            }),
            el("p", { class: "muted", text: `模型: ${res.model}` }),
          ]),
          !res.dry_run
            ? el("button", {
                class: "btn primary",
                text: "立即刷这批 AI 新题",
                onclick: () => {
                  switchTab("quiz");
                  startQuiz({ mode: "quiz", topic: "all", source: "generated", limit: 0, shuffle: false });
                },
              })
            : null,
        ])
      );
      res.questions.forEach((q) => {
        panel.appendChild(
          el("div", { class: "item-card" }, [
            el("div", { class: "btn-row" }, [
              el("span", { class: "badge primary mono", text: q.qid }),
              el("span", { class: "badge neutral", text: q.topic_title }),
              el("span", { class: "badge warn", text: QTYPE_TEXT[q.qtype] || q.qtype }),
              el("span", { class: "badge success", text: `答案: ${q.answer.join("")}` }),
            ]),
            el("p", { style: "margin: 8px 0 4px; font-weight: 600", text: q.prompt }),
            el("div", { class: "muted", text: `解析: ${q.explanation}` }),
          ])
        );
      });
      showToast(res.dry_run ? "预览生成成功" : `成功入库 ${res.count} 道新检测题`);
      loadBatches();
      loadOverview();
    } catch (err) {
      showToast(err.message, true);
    } finally {
      btn.disabled = false;
      btn.textContent = "生成检测题";
    }
  }

  async function loadBatches() {
    try {
      const data = await api("/api/batches");
      const box = document.getElementById("batches-container");
      box.innerHTML = "";
      if (!data.batches.length) {
        box.appendChild(el("p", { class: "muted", text: "暂无刷新批次。" }));
        return;
      }
      const tbody = el("tbody");
      data.batches.forEach((b) => {
        tbody.appendChild(
          el("tr", {}, [
            el("td", { class: "mono", text: b.batch_id }),
            el("td", { text: b.created_at }),
            el("td", { text: b.topic }),
            el("td", { class: "mono", text: b.model }),
            el("td", { text: `${b.active_count} / ${b.question_count}` }),
          ])
        );
      });
      box.appendChild(
        el("div", { class: "table-wrap" }, [
          el("table", {}, [
            el("thead", {}, [
              el("tr", {}, [
                el("th", { text: "Batch ID" }),
                el("th", { text: "时间" }),
                el("th", { text: "主题" }),
                el("th", { text: "模型" }),
                el("th", { text: "有效/总数" }),
              ]),
            ]),
            tbody,
          ]),
        ])
      );
    } catch (err) {
      showToast(err.message, true);
    }
  }

  // --- History ---
  async function loadHistory(selectedId = null) {
    try {
      const data = await api("/api/history?limit=50");
      const list = document.getElementById("history-list");
      list.innerHTML = "";
      if (!data.sessions.length) {
        list.appendChild(el("p", { class: "muted", text: "暂无答题记录，先去做一次测验吧。" }));
        document.getElementById("history-detail").textContent = "暂无记录明细。";
        return;
      }
      const targetId = selectedId || data.sessions[0].session_id;
      STATE.activeHistoryId = targetId;

      data.sessions.forEach((s) => {
        list.appendChild(
          el(
            "button",
            {
              class: `session-item ${s.session_id === targetId ? "active" : ""}`,
              onclick: () => loadHistory(s.session_id),
            },
            [
              el("div", { class: "session-top" }, [
                el("span", { text: `#${s.session_id} · ${MODE_TEXT[s.mode] || s.mode}` }),
                el("span", {
                  class: s.accuracy !== null && s.accuracy >= 85 ? "badge success" : s.accuracy !== null && s.accuracy < 60 ? "badge danger" : "badge primary",
                  text: s.answered_count ? `${s.correct_count}/${s.answered_count} (${s.accuracy}%)` : "未作答",
                }),
              ]),
              el("div", { class: "session-meta", text: `${s.started_at} · 主题: ${s.topic} · 题源: ${SOURCE_TEXT[s.source] || s.source}` }),
            ]
          )
        );
      });
      await loadHistoryDetail(targetId);
    } catch (err) {
      showToast(err.message, true);
    }
  }

  async function loadHistoryDetail(sessionId) {
    const detail = document.getElementById("history-detail");
    const title = document.getElementById("history-detail-title");
    detail.innerHTML = "加载中...";
    try {
      const data = await api(`/api/history/${sessionId}`);
      const s = data.session;
      title.textContent = `记录明细 #${s.session_id}（${MODE_TEXT[s.mode] || s.mode}）`;
      detail.innerHTML = "";
      detail.appendChild(
        el("p", {
          class: "muted",
          style: "margin-bottom: 14px",
          text: `${s.started_at} · 成绩: ${s.correct_count}/${s.answered_count}${s.accuracy !== null ? ` (${s.accuracy}%)` : ""}`,
        })
      );

      if (s.mode === "review") {
        if (!data.review_ratings.length) {
          detail.appendChild(el("p", { class: "muted", text: "无复盘记录。" }));
          return;
        }
        data.review_ratings.forEach((r) => {
          detail.appendChild(
            el("div", { class: "attempt-card" }, [
              el("div", { class: "btn-row" }, [
                el("span", { class: "badge mono neutral", text: r.rid }),
                el("span", { class: r.score === 2 ? "badge success" : r.score === 1 ? "badge warn" : "badge danger", text: `自评 ${r.score}/2` }),
              ]),
              r.note ? el("p", { style: "margin: 8px 0 0", text: `笔记：${r.note}` }) : null,
            ])
          );
        });
        return;
      }

      if (!data.attempts.length) {
        detail.appendChild(el("p", { class: "muted", text: "本次会话暂无答题记录。" }));
        return;
      }
      data.attempts.forEach((a, idx) => {
        detail.appendChild(
          el("div", { class: "attempt-card" }, [
            el("div", { class: "btn-row" }, [
              el("span", { class: a.is_correct ? "badge success" : "badge danger", text: a.is_correct ? "✅ 正确" : "❌ 错误" }),
              el("span", { class: "badge neutral mono", text: `#${idx + 1} ${a.qid}` }),
              el("span", { class: "badge neutral", text: SOURCE_TEXT[a.question_source] || a.question_source }),
              el("span", { class: "muted mono", text: `你的答案: ${a.user_answer || "空"} · 正确答案: ${a.correct_answer || "-"}` }),
            ]),
            a.prompt_snapshot ? el("p", { style: "margin: 8px 0 4px; font-weight: 550", text: a.prompt_snapshot }) : null,
            a.explanation_snapshot ? el("div", { class: "muted", text: `解析: ${a.explanation_snapshot}` }) : null,
          ])
        );
      });
    } catch (err) {
      detail.textContent = err.message;
    }
  }

  // --- Review ---
  async function loadReview() {
    try {
      const data = await api("/api/review");
      STATE.reviewItems = data.items;
      const list = document.getElementById("review-list");
      list.innerHTML = "";
      data.items.forEach((item) => {
        const draft = STATE.reviewDraft[item.rid] || { score: null, note: "" };
        const pointsBox = el("div", { class: "feedback-box ok hidden", style: "margin-top: 10px" }, [
          el("strong", { text: "参考要点：" }),
          el("ul", { style: "margin: 6px 0 4px; padding-left: 18px" }, item.key_points.map((p) => el("li", { text: p }))),
          el("div", { class: "muted", text: `参考：${item.reference}` }),
        ]);

        const noteInput = el("textarea", {
          rows: 2,
          placeholder: "先写下你的回答思路（可选，会随自评一起保存）...",
        });
        noteInput.value = draft.note || "";
        noteInput.addEventListener("input", () => {
          STATE.reviewDraft[item.rid] = { ...(STATE.reviewDraft[item.rid] || {}), note: noteInput.value };
        });

        const pills = el("div", { class: "rating-pills" });
        const labels = ["0 · 未掌握", "1 · 部分掌握", "2 · 完全掌握"];
        labels.forEach((lbl, score) => {
          const btn = el("button", {
            class: `pill-btn ${draft.score === score ? `active-${score}` : ""}`,
            text: lbl,
            onclick: () => {
              STATE.reviewDraft[item.rid] = { ...(STATE.reviewDraft[item.rid] || {}), score, note: noteInput.value };
              Array.from(pills.children).forEach((c, i) => {
                c.className = `pill-btn ${i === score ? `active-${score}` : ""}`;
              });
            },
          });
          pills.appendChild(btn);
        });

        list.appendChild(
          el("div", { class: "item-card" }, [
            el("div", { class: "btn-row" }, [
              el("span", { class: "badge neutral mono", text: item.rid }),
              el("span", { class: "badge neutral", text: item.topic_title }),
              item.latest_score !== null && item.latest_score !== undefined
                ? el("span", { class: item.latest_score === 2 ? "badge success" : item.latest_score === 1 ? "badge warn" : "badge danger", text: `上次自评 ${item.latest_score}/2` })
                : el("span", { class: "badge neutral", text: "未评" }),
            ]),
            el("p", { style: "margin: 8px 0 10px; font-weight: 600", text: item.prompt }),
            noteInput,
            el("div", { style: "margin-top: 8px" }, [
              el("button", {
                class: "btn small",
                text: "显示 / 隐藏参考要点",
                onclick: () => pointsBox.classList.toggle("hidden"),
              }),
            ]),
            pointsBox,
            pills,
          ])
        );
      });
    } catch (err) {
      showToast(err.message, true);
    }
  }

  async function saveReview() {
    const ratings = Object.entries(STATE.reviewDraft)
      .filter(([, v]) => v && (v.score === 0 || v.score === 1 || v.score === 2))
      .map(([rid, v]) => ({ rid, score: v.score, note: v.note || "" }));
    if (!ratings.length) {
      showToast("请至少给 1 道复盘题选择掌握度（0/1/2）。", true);
      return;
    }
    try {
      const res = await api("/api/review/submit", {
        method: "POST",
        body: JSON.stringify({ topic: "all", ratings }),
      });
      STATE.reviewDraft = {};
      showToast(`已保存复盘记录 #${res.session_id}（${res.rated} 题，完全掌握 ${res.full_mastered} 题）`);
      loadReview();
      loadOverview();
    } catch (err) {
      showToast(err.message, true);
    }
  }

  // --- Challenges ---
  async function loadChallenges() {
    const list = document.getElementById("challenges-list");
    list.innerHTML = "评测中...";
    try {
      const data = await api("/api/challenges");
      list.innerHTML = "";
      list.appendChild(
        el("div", { class: "muted", style: "margin-bottom: 6px", text: `当前通过：${data.passed}/${data.total} 题` })
      );
      data.challenges.forEach((c) => {
        const cls = c.status === "PASS" ? "success" : c.status === "TODO" ? "warn" : "danger";
        const solHolder = el("div");
        list.appendChild(
          el("div", { class: "item-card" }, [
            el("div", { class: "panel-header", style: "margin-bottom: 8px" }, [
              el("div", { class: "btn-row" }, [
                el("span", { class: `badge ${cls}`, text: c.status }),
                el("strong", { text: `[${c.cid}] ${c.title}` }),
              ]),
              el("button", {
                class: "btn small",
                text: "查看 / 隐藏参考答案",
                onclick: async () => {
                  if (solHolder.children.length) {
                    solHolder.innerHTML = "";
                    return;
                  }
                  try {
                    const sol = await api(`/api/challenges/${c.cid}/solution`);
                    solHolder.appendChild(el("pre", { class: "code-block", text: sol.code }));
                  } catch (err) {
                    showToast(err.message, true);
                  }
                },
              }),
            ]),
            el("div", { class: "muted mono", text: `文件: ${c.file_path}` }),
            el("div", { style: "margin-top: 6px; font-size: 13px", text: `结果: ${c.message}` }),
            c.status !== "PASS" ? el("div", { class: "muted", style: "margin-top: 4px", text: `提示: ${c.hint}` }) : null,
            solHolder,
          ])
        );
      });
    } catch (err) {
      list.textContent = err.message;
    }
  }

  // --- Wire up ---
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });
  document.getElementById("quick-start-quiz").addEventListener("click", () => {
    switchTab("quiz");
    startQuiz({ mode: "quiz", topic: "all", source: "all", limit: 0, shuffle: true });
  });
  document.getElementById("quick-start-wrong").addEventListener("click", () => {
    switchTab("quiz");
    startQuiz({ mode: "wrong", topic: "all", source: "all", limit: 0, shuffle: false });
  });
  document.getElementById("quick-go-refresh").addEventListener("click", () => switchTab("refresh"));
  document.getElementById("btn-start-quiz").addEventListener("click", () => startQuiz());
  document.getElementById("btn-refresh-llm").addEventListener("click", runRefresh);
  document.getElementById("btn-reload-batches").addEventListener("click", loadBatches);
  document.getElementById("btn-reload-history").addEventListener("click", () => loadHistory(STATE.activeHistoryId));
  document.getElementById("btn-save-review").addEventListener("click", saveReview);
  document.getElementById("btn-run-challenges").addEventListener("click", loadChallenges);

  loadOverview();
})();
