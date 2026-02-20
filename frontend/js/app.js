/**
 * LexAI — Chat Interface Logic
 * Handles chat sidebar, messaging, file uploads on chat.html
 */

let currentChatId = null;

// ─────────────── View Tab Switching (removed — no tabs) ───────────────

// ─────────────── Initialization ───────────────
document.addEventListener("DOMContentLoaded", () => {
    lucide.createIcons();

    // Guard: redirect to login if not authenticated
    if (!isLoggedIn()) {
        window.location.href = "/";
        return;
    }

    initChat();

    // Close any open chat menus when clicking elsewhere
    document.addEventListener("click", (e) => {
        if (!e.target.closest(".chat-item-menu") && !e.target.closest(".chat-menu-btn")) {
            document.querySelectorAll(".chat-item-menu.open").forEach((m) => m.classList.remove("open"));
        }
    });
});

async function initChat() {
    // Load user info
    const user = getStoredUser();
    if (user) {
        setUserUI(user.username);
    } else {
        try {
            const me = await apiGetMe();
            setStoredUser({ id: me.id, username: me.username });
            setUserUI(me.username);
        } catch {
            clearToken();
            window.location.href = "/";
            return;
        }
    }

    await loadChatHistory();
}

function setUserUI(username) {
    document.getElementById("userName").textContent = username;
    document.getElementById("userAvatar").textContent = username.charAt(0).toUpperCase();
}

// ─────────────── Sign Out ───────────────
function handleSignOut() {
    clearToken();
    window.location.href = "/";
}

// ─────────────── Chat History ───────────────
async function loadChatHistory() {
    if (!isLoggedIn()) return;

    try {
        const chats = await apiGetChats();
        const list = document.getElementById("historyList");
        list.innerHTML = "";

        chats.forEach((chat) => {
            const li = document.createElement("li");
            li.dataset.chatId = chat.id;
            if (chat.id === currentChatId) li.classList.add("active");

            // Title text (editable on rename)
            const titleSpan = document.createElement("span");
            titleSpan.className = "chat-title";
            titleSpan.textContent = chat.title;
            titleSpan.onclick = () => selectChat(chat.id, li);

            // Three-dot menu button
            const menuBtn = document.createElement("button");
            menuBtn.className = "chat-menu-btn";
            menuBtn.innerHTML = "⋮";
            menuBtn.title = "Options";
            menuBtn.onclick = (e) => {
                e.stopPropagation();
                // Close all other menus
                document.querySelectorAll(".chat-item-menu.open").forEach((m) => m.classList.remove("open"));
                menu.classList.toggle("open");
            };

            // Dropdown menu
            const menu = document.createElement("div");
            menu.className = "chat-item-menu";

            const renameBtn = document.createElement("button");
            renameBtn.textContent = "✏️ Rename";
            renameBtn.onclick = (e) => {
                e.stopPropagation();
                menu.classList.remove("open");
                startRename(li, chat.id, titleSpan);
            };

            const deleteBtn = document.createElement("button");
            deleteBtn.textContent = "🗑️ Delete";
            deleteBtn.onclick = (e) => {
                e.stopPropagation();
                menu.classList.remove("open");
                deleteChat(chat.id);
            };

            menu.appendChild(renameBtn);
            menu.appendChild(deleteBtn);

            li.appendChild(titleSpan);
            li.appendChild(menuBtn);
            li.appendChild(menu);
            list.appendChild(li);
        });
    } catch (err) {
        console.error("Failed to load chat history:", err);
    }
}

// ─────────────── Rename Chat ───────────────
function startRename(li, chatId, titleSpan) {
    const oldTitle = titleSpan.textContent;

    const input = document.createElement("input");
    input.type = "text";
    input.className = "rename-input";
    input.value = oldTitle;

    titleSpan.replaceWith(input);
    input.focus();
    input.select();

    const finishRename = async () => {
        const newTitle = input.value.trim();
        if (newTitle && newTitle !== oldTitle) {
            try {
                await apiRenameChat(chatId, newTitle);
                titleSpan.textContent = newTitle;
            } catch (err) {
                console.error("Failed to rename:", err);
                titleSpan.textContent = oldTitle;
            }
        }
        input.replaceWith(titleSpan);
    };

    input.addEventListener("blur", finishRename);
    input.addEventListener("keydown", (e) => {
        if (e.key === "Enter") { input.blur(); }
        if (e.key === "Escape") { input.value = oldTitle; input.blur(); }
    });
}

// ─────────────── Delete Chat ───────────────
async function deleteChat(chatId) {
    if (!confirm("Delete this chat? This cannot be undone.")) return;

    try {
        await apiDeleteChat(chatId);
        if (currentChatId === chatId) {
            currentChatId = null;
            document.getElementById("welcomeSection").style.display = "flex";
            document.getElementById("chatSection").style.display = "none";
        }
        await loadChatHistory();
    } catch (err) {
        console.error("Failed to delete chat:", err);
    }
}

async function selectChat(chatId, liElement) {
    currentChatId = chatId;

    // Highlight in sidebar
    document.querySelectorAll("#historyList li").forEach((li) => li.classList.remove("active"));
    if (liElement) liElement.classList.add("active");

    // Switch from welcome to chat view
    document.getElementById("welcomeSection").style.display = "none";
    document.getElementById("chatSection").style.display = "flex";

    await loadMessages(chatId);
}

async function loadMessages(chatId) {
    const chatBox = document.getElementById("chatBox");
    chatBox.innerHTML = "";

    try {
        const messages = await apiGetMessages(chatId);

        if (messages.length === 0) {
            appendMessage("ai", "This is a new chat. Upload a document or ask a question to begin.");
            return;
        }

        messages.forEach((msg) => {
            appendMessage(msg.role === "user" ? "user" : "ai", msg.content);
        });

        chatBox.scrollTop = chatBox.scrollHeight;
    } catch (err) {
        console.error("Failed to load messages:", err);
        appendMessage("ai", "Failed to load messages. Please try again.");
    }
}

// ─────────────── Messaging ───────────────
async function sendMessage() {
    if (!isLoggedIn()) {
        window.location.href = "/";
        return;
    }

    const input = document.getElementById("chatInput");
    const text = input.value.trim();
    if (!text) return;

    // Create a new chat if none is selected
    if (!currentChatId) {
        try {
            const chat = await apiCreateChat();
            currentChatId = chat.id;
            await loadChatHistory();
            // Highlight the new chat
            const newLi = document.querySelector(`#historyList li[data-chat-id="${chat.id}"]`);
            if (newLi) newLi.classList.add("active");
        } catch (err) {
            console.error("Failed to create chat:", err);
            return;
        }
    }

    // Switch to chat view
    document.getElementById("welcomeSection").style.display = "none";
    document.getElementById("chatSection").style.display = "flex";

    // Show user message immediately
    appendMessage("user", text);
    input.value = "";

    // Show thinking indicator
    const thinkingEl = showThinking();

    try {
        // Backend now returns { user_message, ai_message }
        const result = await apiSendMessage(currentChatId, text);

        // Remove thinking indicator
        removeThinking(thinkingEl);

        // Display AI response
        if (result.ai_message) {
            appendMessage("ai", result.ai_message.content);
        }

        loadChatHistory(); // refresh title
    } catch (err) {
        removeThinking(thinkingEl);
        appendMessage("ai", `Error: ${err.message}`);
    }
}

function appendMessage(role, content) {
    const chatBox = document.getElementById("chatBox");
    const wrapper = document.createElement("div");
    wrapper.className = `msg-row ${role}`;

    const avatar = document.createElement("div");
    avatar.className = `msg-avatar ${role}`;
    if (role === "ai") {
        avatar.innerHTML = "⚖";
    } else {
        const user = getStoredUser();
        avatar.textContent = user ? user.username.charAt(0).toUpperCase() : "U";
    }

    const bubble = document.createElement("div");
    bubble.className = `msg ${role}`;
    bubble.textContent = content;

    if (role === "user") {
        wrapper.appendChild(bubble);
        wrapper.appendChild(avatar);
    } else {
        wrapper.appendChild(avatar);
        wrapper.appendChild(bubble);
    }

    chatBox.appendChild(wrapper);
    chatBox.scrollTop = chatBox.scrollHeight;
}

// ─── Thinking Indicator ───
function showThinking() {
    const chatBox = document.getElementById("chatBox");
    const wrapper = document.createElement("div");
    wrapper.className = "msg-row ai";

    const avatar = document.createElement("div");
    avatar.className = "msg-avatar ai";
    avatar.innerHTML = "⚖";

    const bubble = document.createElement("div");
    bubble.className = "msg ai thinking";
    bubble.innerHTML = '<span class="dot-pulse"><span></span><span></span><span></span></span> Analyzing your document...';

    wrapper.appendChild(avatar);
    wrapper.appendChild(bubble);
    chatBox.appendChild(wrapper);
    chatBox.scrollTop = chatBox.scrollHeight;
    return wrapper;
}

function removeThinking(el) {
    if (el && el.parentNode) {
        el.parentNode.removeChild(el);
    }
}

// ─────────────── Quick Actions ───────────────
function quickAction(prompt) {
    document.getElementById("chatInput").value = prompt;
    sendMessage();
}

// ─────────────── File Upload ───────────────
async function handleFileUpload(input) {
    if (!input.files || !input.files[0]) return;

    if (!isLoggedIn()) {
        window.location.href = "/";
        return;
    }

    const file = input.files[0];

    if (!currentChatId) {
        try {
            const chat = await apiCreateChat(file.name);
            currentChatId = chat.id;
            await loadChatHistory();
        } catch (err) {
            console.error("Failed to create chat:", err);
            return;
        }
    }

    // Switch to chat view
    document.getElementById("welcomeSection").style.display = "none";
    document.getElementById("chatSection").style.display = "flex";

    appendMessage("user", `📎 Uploading: ${file.name}...`);

    // Show thinking while processing
    const thinkingEl = showThinking();

    try {
        await apiUploadDocument(currentChatId, file);
        removeThinking(thinkingEl);
        // Reload messages to show the AI processing confirmation
        await loadMessages(currentChatId);
    } catch (err) {
        removeThinking(thinkingEl);
        appendMessage("ai", `Upload failed: ${err.message}`);
    }

    input.value = "";
}

// ─────────────── New Chat ───────────────
async function startNewChat() {
    if (!isLoggedIn()) {
        window.location.href = "/";
        return;
    }

    try {
        const chat = await apiCreateChat();
        currentChatId = chat.id;
        await loadChatHistory();

        // Show welcome again
        document.getElementById("welcomeSection").style.display = "flex";
        document.getElementById("chatSection").style.display = "none";

        // Highlight new chat
        const allItems = document.querySelectorAll("#historyList li");
        allItems.forEach((li) => li.classList.remove("active"));
        if (allItems.length > 0) allItems[0].classList.add("active");
    } catch (err) {
        console.error("Failed to create new chat:", err);
    }
}