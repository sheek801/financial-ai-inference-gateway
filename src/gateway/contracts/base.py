from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
# Strict ID formats keep PII from being smuggled through an ID field.
SessionId = Annotated[str, Field(pattern=r"^ses_[A-Za-z0-9]{22}$")]
ActionId = Annotated[str, Field(pattern=r"^act_[A-Za-z0-9]{22}$")]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
