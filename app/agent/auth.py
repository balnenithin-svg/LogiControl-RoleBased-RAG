
from datetime import datetime, timezone
from typing import Any, Collection

from fastapi import HTTPException


def authenticate_supabase_user(
    supabase: Any,
    access_token: str,
    allowed_roles: Collection[str],
) -> dict[str, str]:
    """Verify a Supabase session and return the authenticated user and role."""

    try:
        auth_response = supabase.auth.get_user(access_token)
        auth_user = auth_response.user
    except Exception:
        raise HTTPException(
            status_code=401,
            detail="Invalid or expired Supabase session"
        )

    if not auth_user:
        raise HTTPException(
            status_code=401,
            detail="Supabase user could not be verified"
        )

    app_metadata = getattr(auth_user, "app_metadata", {}) or {}

    if str(app_metadata.get("status", "")).lower() == "inactive":
        raise HTTPException(
            status_code=403,
            detail="This account has been deactivated"
        )

    banned_until = getattr(auth_user, "banned_until", None)

    if banned_until:
        try:
            banned_time = datetime.fromisoformat(
                str(banned_until).replace("Z", "+00:00")
            )

            if banned_time.tzinfo is None:
                banned_time = banned_time.replace(tzinfo=timezone.utc)

            if banned_time > datetime.now(timezone.utc):
                raise HTTPException(
                    status_code=403,
                    detail="This account is currently suspended"
                )

        except ValueError:
            raise HTTPException(
                status_code=401,
                detail="Unable to validate account suspension status"
            )

    try:
        profile_response = (
            supabase.table("profiles")
            .select("role,status")
            .eq("id", str(auth_user.id))
            .maybe_single()
            .execute()
        )
        profile = profile_response.data

    except Exception:
        raise HTTPException(
            status_code=503,
            detail="Unable to verify user profile"
        )

    if not profile:
        raise HTTPException(
            status_code=403,
            detail="User profile not found"
        )

    profile_status = profile.get("status")
    if profile_status is not None:
        normalized_status = str(profile_status).strip().casefold()

        if normalized_status == "inactive":
            raise HTTPException(
                status_code=403,
                detail="This account has been deactivated"
            )

        if normalized_status != "active":
            raise HTTPException(
                status_code=403,
                detail="Invalid or unauthorized user profile status"
            )

    role = profile.get("role")

    if role not in allowed_roles:
        raise HTTPException(
            status_code=403,
            detail="Invalid or unauthorized user role"
        )

    return {
        "user_id": str(auth_user.id),
        "username": auth_user.email or str(auth_user.id),
        "role": role
    }
