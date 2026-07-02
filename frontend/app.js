const $ = (selector) => document.querySelector(selector);
const state = {
  conversations: JSON.parse(localStorage.getItem("legal-agent-conversations") || "[]"),
  currentId: Number(localStorage.getItem("legal-agent-current")) || Date.now(),
  busy: false,
};

const elements = {
  form: $("#chatForm"),
  input: $("#messageInput"),
  send: $("#sendButton"),
  messages: $("#messages"),
  welcome: $("#welcome"),
  scroll: $("#chatScroll"),
  history: $("#historyList"),
  title: $("#currentTitle"),
  sidebar: $("#sidebar"),
  toast: $("#toast"),
};

function currentConversation(create = false) {
  let conversation = state.conversations.find((item) => item.id === state.currentId);
  if (!conversation && create) {
    conversation = { id: state.currentId, title: "新对话", messages: [], createdAt: Date.now() };
    state.conversations.unshift(conversation);
  }
  return conversation;
}

function saveState() {
  localStorage.setItem("legal-agent-conversations", JSON.stringify(state.conversations.slice(0, 30)));
  localStorage.setItem("legal-agent-current", String(state.currentId));
}

function escapeHtml(value = "") {
  return value.replace(/[&<>'"]/g, (char) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", "'": "&#39;", '"': "&quot;" })[char]);
}

function formatAnswer(value) {
  return escapeHtml(value)
    .replace(/\*\*(.*?)\*\*/g, "<strong>$1</strong>")
    .replace(/\[(来源\d+)\]/g, "<strong>[$1]</strong>");
}

function renderSources(sources = []) {
  if (!sources.length) return "";
  const chips = sources.map((source) => {
    const label = source.law_name && source.article_no
      ? `${source.law_name} · ${source.article_no}`
      : source.source;
    return `<span class="source-chip">${escapeHtml(label || "未知来源")}</span>`;
  }).join("");
  return `<div class="sources"><div class="sources-title">参考来源</div>${chips}</div>`;
}

function messageTemplate(message) {
  if (message.role === "user") {
    return `<article class="message user"><div class="message-content">${escapeHtml(message.content)}</div></article>`;
  }
  return `<article class="message assistant"><div class="message-avatar">律</div><div class="message-content"><div class="answer-body">${formatAnswer(message.content)}</div>${renderSources(message.sources)}</div></article>`;
}

function renderConversation() {
  const conversation = currentConversation();
  const messages = conversation?.messages || [];
  elements.welcome.hidden = messages.length > 0;
  elements.messages.innerHTML = messages.map(messageTemplate).join("");
  elements.title.textContent = conversation?.title || "新对话";
  renderHistory();
  if (messages.length) {
    requestAnimationFrame(scrollToBottom);
  } else {
    elements.scroll.scrollTop = 0;
  }
}

function renderHistory() {
  elements.history.innerHTML = state.conversations.length
    ? state.conversations.map((item) => `<button class="history-item ${item.id === state.currentId ? "active" : ""}" data-id="${item.id}">${escapeHtml(item.title)}</button>`).join("")
    : '<div class="empty-history">还没有对话记录</div>';
}

function scrollToBottom() {
  elements.scroll.scrollTop = elements.scroll.scrollHeight;
}

function resizeInput() {
  elements.input.style.height = "auto";
  elements.input.style.height = `${Math.min(elements.input.scrollHeight, 150)}px`;
  elements.send.disabled = !elements.input.value.trim() || state.busy;
}

function showToast(text) {
  elements.toast.textContent = text;
  elements.toast.classList.add("show");
  clearTimeout(showToast.timer);
  showToast.timer = setTimeout(() => elements.toast.classList.remove("show"), 2200);
}

function showTyping() {
  elements.messages.insertAdjacentHTML("beforeend", '<article class="message assistant" id="typing"><div class="message-avatar">律</div><div class="typing"><i></i><i></i><i></i></div></article>');
  scrollToBottom();
}

async function sendMessage(text) {
  if (!text || state.busy) return;
  const conversation = currentConversation(true);
  conversation.messages.push({ role: "user", content: text });
  if (conversation.title === "新对话") conversation.title = text.slice(0, 18) + (text.length > 18 ? "…" : "");
  state.busy = true;
  elements.input.value = "";
  resizeInput();
  saveState();
  renderConversation();
  showTyping();

  try {
    const response = await fetch("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ user_id: 1, conversation_id: conversation.id, message: text }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "请求失败");
    conversation.messages.push({ role: "assistant", content: data.answer, sources: data.sources || [] });
  } catch (error) {
    conversation.messages.push({ role: "assistant", content: `暂时无法完成回答：${error.message}\n\n请确认模型配置、RAG 索引和后端服务均正常。`, sources: [] });
    showToast("请求失败，请检查后端服务");
  } finally {
    state.busy = false;
    saveState();
    renderConversation();
    resizeInput();
    elements.input.focus();
  }
}

function startNewChat() {
  state.currentId = Date.now();
  saveState();
  renderConversation();
  elements.input.focus();
  elements.sidebar.classList.remove("open");
}

elements.input.addEventListener("input", resizeInput);
elements.input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    elements.form.requestSubmit();
  }
});
elements.form.addEventListener("submit", (event) => {
  event.preventDefault();
  sendMessage(elements.input.value.trim());
});
document.querySelectorAll(".suggestion").forEach((button) => button.addEventListener("click", () => sendMessage(button.dataset.prompt)));
$("#newChat").addEventListener("click", startNewChat);
$("#clearChat").addEventListener("click", () => {
  const conversation = currentConversation();
  if (conversation) conversation.messages = [];
  saveState();
  renderConversation();
  showToast("已清空当前对话");
});
$("#knowledgeButton").addEventListener("click", () => showToast("已载入 6 部现行法律文档"));
$("#menuButton").addEventListener("click", () => elements.sidebar.classList.add("open"));
$("#sidebarClose").addEventListener("click", () => elements.sidebar.classList.remove("open"));
elements.history.addEventListener("click", (event) => {
  const button = event.target.closest("[data-id]");
  if (!button) return;
  state.currentId = Number(button.dataset.id);
  saveState();
  renderConversation();
  elements.sidebar.classList.remove("open");
});

renderConversation();
resizeInput();
