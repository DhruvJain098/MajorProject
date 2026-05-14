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

    // Reset to chat tab
    switchTab("chat");

    await loadMessages(chatId);

    // Load clause badge count (non-blocking)
    try {
        const clauses = await apiGetChatClauses(chatId);
        const present = clauses.filter((c) => c.status === "PRESENT");
        const badge = document.getElementById("clauseBadge");
        if (present.length > 0) {
            badge.textContent = present.length;
            badge.style.display = "inline-flex";
        } else {
            badge.style.display = "none";
        }
    } catch {
        document.getElementById("clauseBadge").style.display = "none";
    }
}

async function loadMessages(chatId) {
    const chatBox = document.getElementById("chatBox");
    chatBox.innerHTML = "";

    try {
        const messages = await apiGetMessages(chatId);

        // Guard against race condition: user switched chats while fetching
        if (currentChatId !== chatId) return;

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

        // Start polling for clause extraction results (runs async in background)
        startClausePolling(currentChatId);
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

    // Reset state
    currentChatId = null;
    
    // Clear UI
    document.getElementById("chatBox").innerHTML = "";
    document.getElementById("clausesList").innerHTML = "";
    document.getElementById("clauseCount").textContent = "Loading...";
    document.getElementById("clauseBadge").style.display = "none";
    document.getElementById("chatInput").value = "";

    // Show welcome section
    document.getElementById("welcomeSection").style.display = "flex";
    document.getElementById("chatSection").style.display = "none";

    // Unhighlight sidebar history
    const allItems = document.querySelectorAll("#historyList li");
    allItems.forEach((li) => li.classList.remove("active"));
    
    // Reset tabs
    switchTab("chat");
}

// ─────────────── Tab Switching ───────────────
function switchTab(tabName) {
    // Update tab buttons
    document.querySelectorAll(".view-tab").forEach((btn) => {
        btn.classList.toggle("active", btn.dataset.tab === tabName);
    });

    // Toggle panels
    const chatPanel = document.getElementById("chatPanel");
    const clausesPanel = document.getElementById("clausesPanel");

    if (tabName === "chat") {
        chatPanel.style.display = "flex";
        clausesPanel.style.display = "none";
    } else {
        chatPanel.style.display = "none";
        clausesPanel.style.display = "flex";
        if (currentChatId) loadClauses(currentChatId);
    }

    // Re-render Lucide icons for newly visible elements
    lucide.createIcons();
}

// ─────────────── Clause Loading & Rendering ───────────────
let clausePollingTimer = null;

async function loadClauses(chatId) {
    const clausesList = document.getElementById("clausesList");
    const clauseCount = document.getElementById("clauseCount");
    const clausesEmpty = document.getElementById("clausesEmpty");

    try {
        const clauses = await apiGetChatClauses(chatId);

        // Guard against race condition: user switched chats while fetching
        if (currentChatId !== chatId) return;

        if (!clauses || clauses.length === 0) {
            clausesList.innerHTML = "";
            clausesEmpty.style.display = "flex";
            clauseCount.textContent = "No clauses found";
            document.getElementById("clauseBadge").style.display = "none";
            return;
        }

        clausesEmpty.style.display = "none";

        const present = clauses.filter((c) => c.status === "PRESENT");
        const notPresent = clauses.filter((c) => c.status !== "PRESENT");
        clauseCount.textContent = `${present.length} found / ${clauses.length} analyzed`;

        // Update badge
        const badge = document.getElementById("clauseBadge");
        if (present.length > 0) {
            badge.textContent = present.length;
            badge.style.display = "inline-flex";
        }

        // Build clause cards
        clausesList.innerHTML = "";

        // Present clauses first
        if (present.length > 0) {
            const presentHeader = document.createElement("div");
            presentHeader.className = "clause-section-header present";
            presentHeader.innerHTML = `<i data-lucide="check-circle-2"></i> Clauses Found (${present.length})`;
            clausesList.appendChild(presentHeader);

            present.forEach((clause) => clausesList.appendChild(renderClauseCard(clause)));
        }

        // Not-present clauses
        if (notPresent.length > 0) {
            const absentHeader = document.createElement("div");
            absentHeader.className = "clause-section-header absent";
            absentHeader.innerHTML = `<i data-lucide="x-circle"></i> Not Found (${notPresent.length})`;
            clausesList.appendChild(absentHeader);

            notPresent.forEach((clause) => clausesList.appendChild(renderClauseCard(clause)));
        }

        lucide.createIcons();
    } catch (err) {
        console.error("Failed to load clauses:", err);
        clauseCount.textContent = "Error loading clauses";
    }
}

function renderClauseCard(clause) {
    const card = document.createElement("div");
    card.className = `clause-card ${clause.status === "PRESENT" ? "present" : "absent"}`;

    const confidencePercent = Math.round(clause.confidence * 100);

    card.innerHTML = `
        <div class="clause-card-header">
            <span class="clause-name">${clause.clause_name}</span>
            <span class="clause-status ${clause.status === "PRESENT" ? "present" : "absent"}">
                ${clause.status === "PRESENT" ? "✓ Present" : "— Not Found"}
            </span>
        </div>
        <div class="clause-confidence">
            <span class="confidence-label">Confidence</span>
            <div class="confidence-bar-track">
                <div class="confidence-bar-fill ${clause.status === "PRESENT" ? "present" : "absent"}"
                     style="width: ${confidencePercent}%"></div>
            </div>
            <span class="confidence-value">${confidencePercent}%</span>
        </div>
        ${clause.status === "PRESENT" && clause.extracted_text ? `
            <div class="clause-text">
                <span class="clause-text-label">Extracted Text</span>
                <p>${escapeHtml(clause.extracted_text)}</p>
            </div>
        ` : ""}
    `;

    return card;
}

function escapeHtml(text) {
    const div = document.createElement("div");
    div.textContent = text;
    return div.innerHTML;
}

// ─────────────── Clause Polling (after upload) ───────────────
function startClausePolling(chatId) {
    stopClausePolling();
    let attempts = 0;
    const maxAttempts = 60; // 5 minutes max

    clausePollingTimer = setInterval(async () => {
        attempts++;
        try {
            const clauses = await apiGetChatClauses(chatId);
            if (clauses && clauses.length > 0) {
                stopClausePolling();

                // Only update DOM if the user is still viewing the chat we were polling for
                if (currentChatId === chatId) {
                    const present = clauses.filter((c) => c.status === "PRESENT");
                    const badge = document.getElementById("clauseBadge");
                    if (present.length > 0) {
                        badge.textContent = present.length;
                        badge.style.display = "inline-flex";
                    }
                    
                    // If user is on clauses tab, refresh
                    const clausesPanel = document.getElementById("clausesPanel");
                    if (clausesPanel && clausesPanel.style.display !== "none") {
                        loadClauses(chatId);
                    }
                }
            }
        } catch (err) {
            console.debug("Clause polling:", err.message);
        }

        if (attempts >= maxAttempts) {
            stopClausePolling();
        }
    }, 5000); // Poll every 5 seconds
}

function stopClausePolling() {
    if (clausePollingTimer) {
        clearInterval(clausePollingTimer);
        clausePollingTimer = null;
    }
}