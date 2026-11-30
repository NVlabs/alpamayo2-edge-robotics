# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 AND MIT
#
# Portions of this file are ported from VLN-CE, https://github.com/jacobkrantz/VLN-CE,
# Copyright (c) 2020 Jacob Krantz, Erik Wijmans, Arjun Majumdar, Dhruv Batra, Stefan Lee, under
# the MIT License. THIRD_PARTY_NOTICES.md in evaluation/VLN-CE has the license text.
"""The RxR-CE episode loader on habitat-lab 0.2.4 and the dataset config schemas of both tasks.

``RxRVLNCEDatasetV1`` is the official VLN-CE loader (``habitat_extensions/task.py`` of
jacobkrantz/VLN-CE at commit 729d141b) registered under the same name, ``RxR-VLN-CE-v1``: one
``{split}_{role}.json.gz`` file per annotation role, a language filter on
``instruction.language``, an episode-id allow-list, and ``ExtendedInstructionData`` for the six
instruction fields of the RxR files (habitat's own ``InstructionData`` accepts only
``instruction_text`` and ``instruction_tokens``, which is why the native loader cannot read
them). The only differences from the official file are the lower-case OmegaConf config fields
(``data_path``, ``split``, ``scenes_dir``, ``content_scenes``, ``roles``, ``languages``,
``episodes_allowed``) that habitat 0.2.4 structured configs use.

R2R keeps habitat's native ``R2RVLN-v1`` loader, which has no allow-list; the R2R schema still
carries ``episodes_allowed`` so the environment wrapper can apply it after loading
(:func:`select_episodes`). Episode ids are compared as strings everywhere: R2R ids load as
integers, RxR ids as strings, and the ground-truth files are keyed by strings.
"""

from __future__ import annotations

import gzip
import json
import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Iterable, Sequence, TypeVar

import attr
from habitat.config.default_structured_configs import DatasetConfig
from habitat.core.dataset import ALL_SCENES_MASK, Dataset, Episode
from habitat.core.registry import registry
from habitat.core.utils import not_none_validator
from habitat.tasks.nav.nav import NavigationGoal
from habitat.tasks.vln.vln import VLNEpisode
from hydra.core.config_store import ConfigStore

if TYPE_CHECKING:
    from omegaconf import DictConfig

DEFAULT_SCENE_PATH_PREFIX = "data/scene_datasets/"
ALL_LANGUAGES_MASK = "*"
ALL_ROLES_MASK = "*"
ALL_EPISODES_MASK = "*"

R2R_DATASET_TYPE = "R2RVLN-v1"
RXR_DATASET_TYPE = "RxR-VLN-CE-v1"

_EpisodeT = TypeVar("_EpisodeT", bound=Episode)


@attr.s(auto_attribs=True)
class ExtendedInstructionData:
    instruction_text: str = attr.ib(default=None, validator=not_none_validator)
    instruction_id: str | None = attr.ib(default=None)
    language: str | None = attr.ib(default=None)
    annotator_id: str | None = attr.ib(default=None)
    edit_distance: float | None = attr.ib(default=None)
    timed_instruction: list[dict[str, float | str]] | None = attr.ib(default=None)
    instruction_tokens: list[str] | None = attr.ib(default=None)
    split: str | None = attr.ib(default=None)


@attr.s(auto_attribs=True, kw_only=True)
class VLNExtendedEpisode(VLNEpisode):
    goals: list[NavigationGoal] | None = attr.ib(default=None)
    reference_path: list[list[float]] | None = attr.ib(default=None)
    instruction: ExtendedInstructionData = attr.ib(default=None, validator=not_none_validator)
    trajectory_id: int | str | None = attr.ib(default=None)


@registry.register_dataset(name=RXR_DATASET_TYPE)
class RxRVLNCEDatasetV1(Dataset):
    """Loads the RxR VLN-CE dataset: the official loader on habitat-lab 0.2.4 config nodes."""

    episodes: list[VLNEpisode]
    annotation_roles: list[str] = ["guide", "follower"]
    languages: list[str] = ["en-US", "en-IN", "hi-IN", "te-IN"]

    def __init__(self, config: DictConfig | None = None) -> None:
        self.episodes = []
        self.config = config

        if config is None:
            return

        for role in self.extract_roles_from_config(config):
            with gzip.open(config.data_path.format(split=config.split, role=role), "rt") as f:
                self.from_json(f.read(), scenes_dir=config.scenes_dir)

        if ALL_SCENES_MASK not in config.content_scenes:
            scenes_to_load = set(config.content_scenes)
            self.episodes = [
                e for e in self.episodes if self.scene_from_scene_path(e.scene_id) in scenes_to_load
            ]

        if ALL_LANGUAGES_MASK not in config.languages:
            languages_to_load = set(config.languages)
            self.episodes = [
                episode
                for episode in self.episodes
                if self._language_from_episode(episode) in languages_to_load
            ]

        if ALL_EPISODES_MASK not in config.episodes_allowed:
            ep_ids_before = {ep.episode_id for ep in self.episodes}
            ep_ids_to_purge = ep_ids_before - set(config.episodes_allowed)
            self.episodes = [
                episode for episode in self.episodes if episode.episode_id not in ep_ids_to_purge
            ]

    def from_json(self, json_str: str, scenes_dir: str | None = None) -> None:
        deserialized = json.loads(json_str)

        for episode in deserialized["episodes"]:
            episode = VLNExtendedEpisode(**episode)

            if scenes_dir is not None:
                if episode.scene_id.startswith(DEFAULT_SCENE_PATH_PREFIX):
                    episode.scene_id = episode.scene_id[len(DEFAULT_SCENE_PATH_PREFIX) :]

                episode.scene_id = os.path.join(scenes_dir, episode.scene_id)

            episode.instruction = ExtendedInstructionData(**episode.instruction)
            episode.instruction.split = self.config.split
            if episode.goals is not None:
                for g_index, goal in enumerate(episode.goals):
                    episode.goals[g_index] = NavigationGoal(**goal)
            self.episodes.append(episode)

    @classmethod
    def extract_roles_from_config(cls, config: DictConfig) -> list[str]:
        if ALL_ROLES_MASK in config.roles:
            return cls.annotation_roles
        assert set(config.roles).issubset(set(cls.annotation_roles))
        return list(config.roles)

    @staticmethod
    def _language_from_episode(episode: VLNExtendedEpisode) -> str:
        return episode.instruction.language


def select_episodes(
    episodes: Iterable[_EpisodeT], episodes_allowed: Sequence[str | int]
) -> list[_EpisodeT]:
    """Keep the episodes whose ``str(episode_id)`` is in ``episodes_allowed``, in their order.

    ``"*"`` anywhere in the list keeps everything. Ids are compared as strings on both sides,
    which is the behaviour the RxR loader's own allow-list has on its string ids and the one the
    native R2R loader (integer ids) lacks.
    """
    allowed = {str(episode_id) for episode_id in episodes_allowed}
    if ALL_EPISODES_MASK in allowed:
        return list(episodes)
    return [episode for episode in episodes if str(episode.episode_id) in allowed]


@dataclass
class R2RVLNCEDatasetConfig(DatasetConfig):
    """habitat's ``R2RVLN-v1`` loader plus an allow-list the environment wrapper applies."""

    type: str = R2R_DATASET_TYPE
    episodes_allowed: list[str] = field(default_factory=lambda: [ALL_EPISODES_MASK])


@dataclass
class RxRVLNCEDatasetConfig(DatasetConfig):
    """Official RxR-CE loader options: ``roles`` picks the ``{role}`` files, ``languages``
    filters on ``instruction.language`` (``"*"`` keeps all), ``episodes_allowed`` is an id
    allow-list (``"*"`` keeps all).
    """

    type: str = RXR_DATASET_TYPE
    roles: list[str] = field(default_factory=lambda: ["guide"])
    languages: list[str] = field(default_factory=lambda: [ALL_LANGUAGES_MASK])
    episodes_allowed: list[str] = field(default_factory=lambda: [ALL_EPISODES_MASK])


DATASET_CONFIG_SCHEMAS = {
    "r2r_vlnce_dataset_config_schema": R2RVLNCEDatasetConfig,
    "rxr_vlnce_dataset_config_schema": RxRVLNCEDatasetConfig,
}
"""ConfigStore option name -> node, group ``habitat/dataset``, package ``habitat.dataset``: a task
yaml selects one with ``- /habitat/dataset: rxr_vlnce_dataset_config_schema``, the way habitat's
``mp3d_r2r.yaml`` selects ``dataset_config_schema``."""


def register_dataset_configs() -> None:
    """Store the dataset schemas in hydra's ``ConfigStore`` (idempotent, runs at import)."""
    store = ConfigStore.instance()
    for name, node in DATASET_CONFIG_SCHEMAS.items():
        store.store(package="habitat.dataset", group="habitat/dataset", name=name, node=node)


register_dataset_configs()
