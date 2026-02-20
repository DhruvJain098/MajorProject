/**
 * LexAI — Auth Page Logic
 * Handles login, registration, and auth state on index.html
 */

document.addEventListener("DOMContentLoaded", () => {
    lucide.createIcons();

    // If already logged in, go straight to chat
    if (isLoggedIn()) {
        window.location.href = "/chat";
        return;
    }
});

// ─────────────── Login ───────────────
async function executeLogin(event) {
    event.preventDefault();
    clearAuthError();

    const email = document.getElementById("loginEmail").value;
    const password = document.getElementById("loginPassword").value;
    const btn = event.target.querySelector(".btn-login");

    btn.textContent = "Signing in...";
    btn.disabled = true;

    try {
        await apiLogin(email, password);
        window.location.href = "/chat";
    } catch (err) {
        showAuthError(err.message);
        btn.textContent = "Login";
        btn.disabled = false;
    }
}

// ─────────────── Register ───────────────
async function executeRegister(event) {
    event.preventDefault();
    clearAuthError();

    const username = document.getElementById("regUsername").value;
    const email = document.getElementById("regEmail").value;
    const password = document.getElementById("regPassword").value;
    const btn = event.target.querySelector(".btn-login");

    btn.textContent = "Creating account...";
    btn.disabled = true;

    try {
        await apiRegister(email, username, password);
        await apiLogin(email, password);
        window.location.href = "/chat";
    } catch (err) {
        showAuthError(err.message);
        btn.textContent = "Create Account";
        btn.disabled = false;
    }
}

// ─────────────── Toggle Login / Register ───────────────
function toggleAuthMode(event) {
    event.preventDefault();
    clearAuthError();

    const loginForm = document.getElementById("loginForm");
    const registerForm = document.getElementById("registerForm");
    const title = document.getElementById("authTitle");
    const subtitle = document.getElementById("authSubtitle");
    const toggleText = document.getElementById("toggleText");
    const toggleLink = document.getElementById("toggleLink");

    if (loginForm.style.display !== "none") {
        loginForm.style.display = "none";
        registerForm.style.display = "block";
        title.textContent = "Create Account";
        subtitle.textContent = "Sign up to start using LexAI.";
        toggleText.textContent = "Already have an account?";
        toggleLink.textContent = "Sign in";
    } else {
        loginForm.style.display = "block";
        registerForm.style.display = "none";
        title.textContent = "Welcome Back!";
        subtitle.textContent = "Log in to access your legal AI workspace.";
        toggleText.textContent = "Don't have an account?";
        toggleLink.textContent = "Sign up here";
    }
}

// ─────────────── Password Visibility ───────────────
function togglePasswordVisibility() {
    const input = document.getElementById("loginPassword");
    const icon = document.getElementById("eyeIcon");
    if (input.type === "password") {
        input.type = "text";
        icon.setAttribute("data-lucide", "eye-off");
    } else {
        input.type = "password";
        icon.setAttribute("data-lucide", "eye");
    }
    lucide.createIcons();
}

// ─────────────── Error Display ───────────────
function showAuthError(message) {
    const el = document.getElementById("authError");
    el.textContent = message;
    el.style.display = "block";
}

function clearAuthError() {
    const el = document.getElementById("authError");
    el.textContent = "";
    el.style.display = "none";
}
