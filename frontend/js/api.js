/**
 * LexAI — API Helper Module
 * All backend API calls go through this file.
 */

const API_BASE = "http://localhost:8000";

// ─────────────────────── Auth Token Management ───────────────────────

function getToken() {
    return localStorage.getItem("lexai_token");
}

function setToken(token) {
    localStorage.setItem("lexai_token", token);
}

function clearToken() {
    localStorage.removeItem("lexai_token");
    localStorage.removeItem("lexai_user");
}

function getStoredUser() {
    const user = localStorage.getItem("lexai_user");
    return user ? JSON.parse(user) : null;
}

function setStoredUser(user) {
    localStorage.setItem("lexai_user", JSON.stringify(user));
}

function isLoggedIn() {
    return !!getToken();
}

// ─────────────────────── HTTP Helper ───────────────────────

async function fetchAPI(endpoint, options = {}) {
    const token = getToken();
    const headers = options.headers || {};

    if (token) {
        headers["Authorization"] = `Bearer ${token}`;
    }

    // Only set Content-Type for non-FormData requests
    if (!(options.body instanceof FormData)) {
        headers["Content-Type"] = "application/json";
    }

    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 300000); // 5 min timeout

    const response = await fetch(`${API_BASE}${endpoint}`, {
        ...options,
        headers,
        signal: controller.signal,
    });

    clearTimeout(timeoutId);

    if (response.status === 401) {
        // Token expired or invalid
        clearToken();
        window.location.reload();
        throw new Error("Session expired. Please sign in again.");
    }

    if (!response.ok) {
        const error = await response.json().catch(() => ({ detail: "Unknown error" }));
        throw new Error(error.detail || `Request failed with status ${response.status}`);
    }

    // Handle 204 No Content
    if (response.status === 204) {
        return null;
    }

    return response.json();
}

// ─────────────────────── Auth API ───────────────────────

async function apiRegister(email, username, password) {
    return fetchAPI("/auth/register", {
        method: "POST",
        body: JSON.stringify({ email, username, password }),
    });
}

async function apiLogin(email, password) {
    const data = await fetchAPI("/auth/login", {
        method: "POST",
        body: JSON.stringify({ email, password }),
    });
    setToken(data.access_token);
    setStoredUser({ id: data.user_id, username: data.username });
    return data;
}

async function apiGetMe() {
    return fetchAPI("/auth/me");
}

// ─────────────────────── Chat API ───────────────────────

async function apiCreateChat(title = "New Chat") {
    return fetchAPI("/chats", {
        method: "POST",
        body: JSON.stringify({ title }),
    });
}

async function apiGetChats() {
    return fetchAPI("/chats");
}

async function apiGetChat(chatId) {
    return fetchAPI(`/chats/${chatId}`);
}

async function apiRenameChat(chatId, title) {
    return fetchAPI(`/chats/${chatId}`, {
        method: "PATCH",
        body: JSON.stringify({ title }),
    });
}

async function apiDeleteChat(chatId) {
    return fetchAPI(`/chats/${chatId}`, {
        method: "DELETE",
    });
}


// ─────────────────────── Message API ───────────────────────

async function apiSendMessage(chatId, content) {
    return fetchAPI(`/chats/${chatId}/messages`, {
        method: "POST",
        body: JSON.stringify({ content }),
    });
}

async function apiGetMessages(chatId) {
    return fetchAPI(`/chats/${chatId}/messages`);
}

// ─────────────────────── Document API ───────────────────────

async function apiUploadDocument(chatId, file) {
    const formData = new FormData();
    formData.append("chat_id", chatId);
    formData.append("file", file);

    return fetchAPI("/documents/upload", {
        method: "POST",
        body: formData,
    });
}

async function apiGetChatDocuments(chatId) {
    return fetchAPI(`/documents/chat/${chatId}`);
}

// ─────────────────────── Clause API ───────────────────────

async function apiGetDocumentClauses(docId) {
    return fetchAPI(`/clauses/document/${docId}`);
}

async function apiGetChatClauses(chatId) {
    return fetchAPI(`/clauses/chat/${chatId}`);
}
