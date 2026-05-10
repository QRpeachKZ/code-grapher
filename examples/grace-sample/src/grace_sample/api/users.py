# MODULE_CONTRACT: Provides REST endpoints for user CRUD.
# Depends on grace_sample.models for the User type.

from grace_sample.models import User
# Deliberately undeclared dependency — surfaces in `verify` as undeclared_edges.
from grace_sample.api import _internal


# START_BLOCK name=read_endpoint
def get_user(user_id: int) -> User:
    return User(id=user_id, email="x@example.com", name="x")
# END_BLOCK


# START_BLOCK name=write_endpoint
def create_user(email: str, name: str) -> User:
    return User(id=_internal.next_id(), email=email, name=name)
# END_BLOCK
