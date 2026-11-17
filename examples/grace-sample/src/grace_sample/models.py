# MODULE_CONTRACT: Pydantic models. No I/O. No imports outside stdlib + pydantic.

from dataclasses import dataclass


# START_BLOCK name=user_model
@dataclass
class User:
    id: int
    email: str
    name: str
# END_BLOCK
