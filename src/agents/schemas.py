"""Contratos Pydantic v2 del comité multi-agente determinista en español."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from src.quant.schemas import AssetType, DataQuality, SnapshotMetadata

Cadence = Literal["daily", "weekly", "quarterly"]
Action = Literal["RUIDO", "VIGILAR", "PROFUNDIZAR", "REVISAR_TESIS"]
Confidence = Literal["baja", "media", "alta"]


class NewsTriageOutput(BaseModel):
    """Resultado del triaje de titulares (¿hay evento material?)."""

    model_config = ConfigDict(extra="forbid")

    has_material_event: bool
    material_headlines: list[str] = Field(default_factory=list)
    summary: str


class FundamentalAnalysisOutput(BaseModel):
    """Análisis fundamental determinista guiado por el snapshot de Capa 0."""

    model_config = ConfigDict(extra="forbid")

    period_summary: str
    strengths: list[str] = Field(default_factory=list)
    red_flags: list[str] = Field(default_factory=list)
    data_caveats: list[str] = Field(default_factory=list)


class DebateArgument(BaseModel):
    """Argumento de una de las partes del debate (Bull o Bear)."""

    model_config = ConfigDict(extra="forbid")

    side: Literal["bull", "bear"]
    thesis_points: list[str] = Field(default_factory=list)
    evidence_cited: list[str] = Field(default_factory=list)
    biggest_risk_or_catalyst: str


class DebateRound(BaseModel):
    """Una ronda completa de debate Bull vs Bear."""

    model_config = ConfigDict(extra="forbid")

    round: int = Field(ge=1, le=2)
    bull: DebateArgument
    bear: DebateArgument


class ManagerDecision(BaseModel):
    """Decisión final del Gestor para el ticker."""

    model_config = ConfigDict(extra="forbid")

    action: Action
    confidence: Confidence
    rationale: str
    memory_comparison: str
    next_watchpoints: list[str] = Field(default_factory=list)
    key_bull_points: list[str] = Field(default_factory=list)
    key_bear_points: list[str] = Field(default_factory=list)


class CommitteeReport(BaseModel):
    """Salida completa y trazable del comité para un ticker."""

    model_config = ConfigDict(extra="forbid")

    ticker: str
    asset_type: AssetType
    cadence: Cadence
    metadata: SnapshotMetadata
    data_quality: DataQuality
    missing_fields: list[str] = Field(default_factory=list)
    action: Action
    news_triage: NewsTriageOutput | None = None
    fundamental_analysis: FundamentalAnalysisOutput | None = None
    debate_rounds: list[DebateRound] = Field(default_factory=list)
    bull_argument: DebateArgument | None = None
    bear_argument: DebateArgument | None = None
    manager_decision: ManagerDecision | None = None
    llm_calls: int = Field(default=0, ge=0)
    providers_used: list[str] = Field(default_factory=list)
    models_used: list[str] = Field(default_factory=list)
    error: str | None = None


__all__ = [
    "Action",
    "Cadence",
    "CommitteeReport",
    "Confidence",
    "DebateArgument",
    "DebateRound",
    "FundamentalAnalysisOutput",
    "ManagerDecision",
    "NewsTriageOutput",
]
