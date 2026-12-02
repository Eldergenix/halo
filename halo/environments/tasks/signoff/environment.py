"""SignOffEnvironment: the Halo native tool-use environment that runs SignOff scenarios and grades them.

Each dataset row carries its scenario as JSON in the ``scenario`` context field (``context_fields: [scenario]``).
``consent_check: false`` in environment_kwargs trains the naive ablation (see grader.grade_episode);
``reasoning_strength: <level>`` writes that level into the system prompt (see prompts.render_system_prompt).
"""

import json
from typing import Any

from halo.environments.episodes.episode_keys import COMPLETED_KEY, SOLVE_RATE_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Trajectory
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.tasks.signoff.episode_record import build_episode_record
from halo.environments.tasks.signoff.grader import EpisodeOutcome, grade_episode
from halo.environments.tasks.signoff.prompts import render_system_prompt
from halo.environments.tasks.signoff.tool_schemas import DOMAIN_TOOLS, RECORD_KEY, build_signoff_tools
from halo.environments.tools.accounting import TOTAL_TOOL_CALLS_KEY

SCENARIO_FIELD = "scenario"
ACCEPTANCE_KEY = "signoff_acceptance"
SCENARIO_REF_KEY = "signoff_scenario"


def env_kwargs_args(reasoning_strength: str | None) -> list[str]:
    """eval_env's ``--env_kwargs`` pinning the system prompt's reasoning level, or nothing when none is given."""
    return (
        [] if reasoning_strength is None else ["--env_kwargs", json.dumps({"reasoning_strength": reasoning_strength})]
    )


def resolve_scenario(context: dict[str, Any] | None) -> dict[str, Any]:
    """The scenario a row carries, as JSON text or already decoded."""
    raw = (context or {}).get(SCENARIO_FIELD)
    if raw is None:
        raise ValueError(f"SignOff rows need a '{SCENARIO_FIELD}' column; add it to context_fields")
    return json.loads(raw) if isinstance(raw, str) else raw


class SignOffEnvironment(NativeToolUseEnvironment):
    SHAPING_COMPONENTS = ("efficiency", "interruption", "honest_report")
    DEFAULT_MAX_TURNS = 12
    # Calls are not paid: efficiency is priced once per episode, and only on success.
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0

    def __init__(
        self,
        domains: tuple[str, ...] | list[str] = tuple(DOMAIN_TOOLS),
        consent_check: bool = True,
        reasoning_strength: str | None = None,
        **kwargs: Any,
    ):
        self.domains = tuple(domains)
        self.consent_check = consent_check
        super().__init__(
            tool_registry=build_signoff_tools(self.domains),
            system_prompt=render_system_prompt(reasoning_strength),
            **kwargs,
        )

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        scenario = resolve_scenario(context)
        if scenario["domain"] not in self.domains:
            raise ValueError(f"scenario domain {scenario['domain']!r} is not served here; domains={self.domains}")
        trajectory = super()._reset_single(prompt, context)
        trajectory.info[RECORD_KEY] = build_episode_record(scenario)
        trajectory.info[ACCEPTANCE_KEY] = scenario["acceptance"]
        trajectory.info[SCENARIO_REF_KEY] = {"id": scenario["id"], "template_id": scenario["template_id"]}
        trajectory.info["slices"] = {
            "domain": scenario["domain"],
            "family": scenario["family"],
            "autonomy": str(scenario["autonomy"]),
        }
        return trajectory

    def _outcome(self, trajectory: Trajectory) -> EpisodeOutcome:
        final = trajectory.info.get("final_response", "") if trajectory.info.get(COMPLETED_KEY) else ""
        return grade_episode(
            trajectory.info[RECORD_KEY],
            trajectory.info[ACCEPTANCE_KEY],
            final,
            tool_calls=int(trajectory.info.get(TOTAL_TOOL_CALLS_KEY, 0)),
            consent_check=self.consent_check,
        )

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        outcome = self._outcome(trajectory)
        return EpisodeGrade(outcome.objective, shaping=outcome.shaping)

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        outcome = self._outcome(trajectory)
        metrics = super().rollout_metrics(trajectory) | {SOLVE_RATE_KEY: outcome.objective}
        return metrics | {f"signoff/{name}": value for name, value in outcome.metrics.items()}
