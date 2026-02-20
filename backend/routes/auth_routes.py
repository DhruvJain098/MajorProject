from fastapi import APIRouter, HTTPException, Depends, status
from models import UserCreate, UserLogin, TokenResponse, UserResponse
from auth import hash_password, verify_password, create_access_token, get_current_user
from database import get_connection

router = APIRouter(prefix="/auth", tags=["Authentication"])


@router.post("/register", response_model=UserResponse, status_code=status.HTTP_201_CREATED)
def register(user: UserCreate):
    """Register a new user."""
    conn = get_connection()
    cursor = conn.cursor(dictionary=True)
    try:
        # Check if email already exists
        cursor.execute("SELECT id FROM users WHERE email = %s", (user.email,))
        if cursor.fetchone():
            raise HTTPException(status_code=400, detail="Email already registered")

        # Hash password and insert user
        hashed = hash_password(user.password)
        cursor.execute(
            "INSERT INTO users (email, username, hashed_password) VALUES (%s, %s, %s)",
            (user.email, user.username, hashed)
        )
        conn.commit()
        user_id = cursor.lastrowid

        # Return created user
        cursor.execute("SELECT id, email, username, created_at FROM users WHERE id = %s", (user_id,))
        new_user = cursor.fetchone()
        return new_user
    except HTTPException:
        raise
    except Exception as e:
        conn.rollback()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        cursor.close()
        conn.close()


@router.post("/login", response_model=TokenResponse)
def login(user: UserLogin):
    """Authenticate user and return JWT token."""
    conn = get_connection()
    cursor = conn.cursor(dictionary=True)
    try:
        cursor.execute("SELECT * FROM users WHERE email = %s", (user.email,))
        db_user = cursor.fetchone()

        if not db_user or not verify_password(user.password, db_user["hashed_password"]):
            raise HTTPException(status_code=401, detail="Invalid email or password")

        token = create_access_token(data={"sub": str(db_user["id"])})
        return TokenResponse(
            access_token=token,
            user_id=db_user["id"],
            username=db_user["username"]
        )
    finally:
        cursor.close()
        conn.close()


@router.get("/me", response_model=UserResponse)
def get_me(user_id: int = Depends(get_current_user)):
    """Get current user profile from JWT token."""
    conn = get_connection()
    cursor = conn.cursor(dictionary=True)
    try:
        cursor.execute("SELECT id, email, username, created_at FROM users WHERE id = %s", (user_id,))
        user = cursor.fetchone()
        if not user:
            raise HTTPException(status_code=404, detail="User not found")
        return user
    finally:
        cursor.close()
        conn.close()
