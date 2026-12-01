# pyright: strict
"""Drift net: pearlarr's boundary models vs the vendored Sonarr/Radarr OpenAPI captures.

Every `arr_models` model is pinned to its component in `schemas/sonarr.schema` / `schemas/radarr.schema`, or
named in `UNPINNED` with why it has none. Each declared field's wire name must exist in the component's
`properties`, and the `QualitySource` vocabulary must match the schema enum. A regen of the captures (see
`schemas/README.md`) that renames or drops a consumed property fails here, naming the model, the field and the
component.

Scope: declared fields only. The `WireModel` write bodies get the same check.
Their `extra="allow"` passthrough of undeclared keys is out of scope by design
(passthrough carries whatever the wire had, so there is nothing to drift).
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pytest
from pydantic import AliasChoices, AliasPath, BaseModel
from pydantic.fields import FieldInfo

from pearlarr import arr_models
from pearlarr.arr_models import (
    AlternateTitle,
    CommandBody,
    CommandFile,
    CommandResource,
    DownloadClientConfig,
    DownloadClientField,
    DownloadClientRecord,
    HistoryPage,
    HistoryRecord,
    ImportRejection,
    Language,
    ManualImportCandidate,
    ManualImportFile,
    MatchedEpisode,
    MovieFile,
    ParsedFileInfo,
    Quality,
    QualityDefinition,
    QualityModel,
    QualitySource,
    QueueRecord,
    RadarrMovie,
    RemotePathMapping,
    Revision,
    SeasonTypeCount,
    SonarrEpisode,
    SonarrEpisodeFile,
    SonarrHistoryRecord,
    SonarrSeries,
)
from pearlarr.boundary import Json
from pearlarr.json_narrow import is_json_list, is_json_obj

_SCHEMA_DIR: Final = Path(__file__).resolve().parent.parent / "schemas"


@dataclass(frozen=True)
class _Schema:
    """One vendored OpenAPI capture, reduced to its `components.schemas` map."""

    name: str
    components: dict[str, Json]

    def component(self, name: str) -> dict[str, Json]:
        node = self.components.get(name)
        assert is_json_obj(node), f"{self.name}.schema has no component {name}"
        return node

    def properties(self, component: str) -> dict[str, Json]:
        props = self.component(component).get("properties")
        assert is_json_obj(props), f"{self.name}:{component} has no properties"
        return props

    def _deref(self, node: Json) -> dict[str, Json]:
        """Resolve one `$ref` hop. A plain object node passes through."""

        assert is_json_obj(node), f"{self.name}: expected an object node, got {type(node).__name__}"
        ref = node.get("$ref")
        if isinstance(ref, str):
            return self.component(ref.removeprefix("#/components/schemas/"))
        return node

    def _alias_path_problem(self, component: str, path: AliasPath) -> str | None:
        """Walk an `AliasPath` through the component. The failing step, or None."""

        node = self.component(component)
        for step in path.path:
            props = node.get("properties")
            # No model reads through an array index, so an index step is a problem like a missing name.
            if not is_json_obj(props) or not isinstance(step, str) or step not in props:
                return f"no property {step!r} on the walked node"
            node = self._deref(props[step])
        return None

    def field_problem(self, component: str, field_name: str, info: FieldInfo) -> str | None:
        """None when the field's wire name resolves in the component. Else the reason."""

        alias = info.validation_alias
        if alias is None or isinstance(alias, str):
            wire = alias or info.alias or field_name
            return None if wire in self.properties(component) else f"no property {wire!r}"
        if isinstance(alias, AliasChoices):
            # Each choice is a candidate wire name. >=1 must exist per schema.
            names = [choice for choice in alias.choices if isinstance(choice, str)]
            assert len(names) == len(alias.choices), f"AliasChoices with a non-str choice: {alias.choices!r}"
            if any(name in self.properties(component) for name in names):
                return None
            return f"none of the alias choices {names!r} are properties"
        return self._alias_path_problem(component, alias)


def _load_schema(name: str) -> _Schema:
    raw: object = json.loads((_SCHEMA_DIR / f"{name}.schema").read_text(encoding="utf-8"))
    assert is_json_obj(raw), f"{name}.schema is not a JSON object"
    components = raw.get("components")
    assert is_json_obj(components), f"{name}.schema has no components"
    schemas = components.get("schemas")
    assert is_json_obj(schemas), f"{name}.schema has no components.schemas"
    return _Schema(name=name, components=schemas)


_SCHEMAS: Final = {name: _load_schema(name) for name in ("sonarr", "radarr")}


@dataclass(frozen=True)
class Spec:
    """One boundary model pinned to its OpenAPI component."""

    model: type[BaseModel]
    component: str
    schemas: tuple[str, ...]
    # Declared fields with no schema property behind them (each justified below).
    exempt: frozenset[str] = frozenset()


_SONARR: Final = ("sonarr",)
_RADARR: Final = ("radarr",)
_BOTH: Final = ("sonarr", "radarr")

# The models with no component to check against.
UNPINNED: Final[frozenset[type[BaseModel]]] = frozenset(
    {
        # A POST /command body is polymorphic (the ManualImportCommand payload), and the spec's Command component
        # models only the generic envelope.
        CommandBody,
        CommandFile,
        # Sonarr v5's, and the capture is v4's.
        SeasonTypeCount,
    }
)

ROSTER: Final = (
    # `seasonType` / `seasonTypes` are Sonarr v5's, and the capture is v4's. `seasonType` defaults to the aired
    # order v4 numbers by, and the empty `seasonTypes` is how the order fetch tells v4 apart.
    Spec(SonarrSeries, "SeriesResource", _SONARR, exempt=frozenset({"seasonType", "seasonTypes"})),
    Spec(AlternateTitle, "AlternateTitleResource", _SONARR),
    Spec(SonarrEpisode, "EpisodeResource", _SONARR),
    Spec(SonarrEpisodeFile, "EpisodeFileResource", _SONARR),
    Spec(ParsedFileInfo, "ParseResource", _SONARR),
    Spec(MatchedEpisode, "EpisodeResource", _SONARR),
    Spec(ManualImportCandidate, "ManualImportResource", _SONARR),
    Spec(ManualImportFile, "ManualImportReprocessResource", _SONARR),
    Spec(QualityDefinition, "QualityDefinitionResource", _SONARR),
    Spec(QueueRecord, "QueueResource", _SONARR),
    Spec(HistoryPage, "HistoryResourcePagingResource", _SONARR),
    Spec(RemotePathMapping, "RemotePathMappingResource", _SONARR),
    Spec(DownloadClientConfig, "DownloadClientConfigResource", _SONARR),
    # `files` reads AliasPath(body -> files): a runtime echo of the polymorphic
    # command body, which the generic Command component doesn't model.
    Spec(CommandResource, "CommandResource", _SONARR, exempt=frozenset({"files"})),
    Spec(RadarrMovie, "MovieResource", _RADARR),
    Spec(MovieFile, "MovieFileResource", _RADARR),
    # `reason` is synthesized by a before-validator from the `data` map
    # (no such property exists). test_history_data_backs_the_reason_lift pins `data`.
    Spec(HistoryRecord, "HistoryResource", _BOTH, exempt=frozenset({"reason"})),
    # `dropped_path` is lifted from `data` the same way, Sonarr only.
    Spec(SonarrHistoryRecord, "HistoryResource", _SONARR, exempt=frozenset({"reason", "dropped_path"})),
    Spec(Quality, "Quality", _BOTH),
    Spec(Revision, "Revision", _BOTH),
    Spec(QualityModel, "QualityModel", _BOTH),
    Spec(Language, "Language", _BOTH),
    Spec(ImportRejection, "ImportRejectionResource", _BOTH),
    Spec(DownloadClientRecord, "DownloadClientResource", _BOTH),
    Spec(DownloadClientField, "Field", _BOTH),
)


def _spec_id(spec: Spec) -> str:
    return spec.model.__name__


def test_every_arr_model_is_pinned_or_named_as_unpinned() -> None:
    defined = {
        model
        for model in vars(arr_models).values()
        if isinstance(model, type) and issubclass(model, BaseModel) and model.__module__ == arr_models.__name__
    }
    assert defined == {spec.model for spec in ROSTER} | UNPINNED


@pytest.mark.parametrize("spec", ROSTER, ids=_spec_id)
def test_only_the_exempt_fields_lack_a_property_in_the_schema(spec: Spec) -> None:
    """Every declared field's wire name resolves in the mapped component(s), and no exempt one does.

    An exempt field the schema has is an exemption to delete: left in, a later rename of it would pass.
    """

    for schema_name in spec.schemas:
        schema = _SCHEMAS[schema_name]
        problems = {
            field_name: problem
            for field_name, info in spec.model.model_fields.items()
            if (problem := schema.field_problem(spec.component, field_name, info)) is not None
        }
        assert set(problems) == spec.exempt, f"{spec.model.__name__} -> {schema.name}:{spec.component}: {problems}"


def test_history_data_backs_the_reason_lift() -> None:
    """The `data` map feeding the synthesized `reason` (both arrs) and `dropped_path` (Sonarr) stays in the schemas."""

    for schema in _SCHEMAS.values():
        assert "data" in schema.properties("HistoryResource"), f"{schema.name}:HistoryResource lost 'data'"


def test_quality_source_enum_matches_sonarr() -> None:
    """QualitySource is set-equal to sonarr.schema's QualitySource enum.

    Sonarr ONLY: Radarr's QualitySource is a disjoint vocabulary (cam, telesync,
    tv, ...) pearlarr's enum never consumes - quality-source matching lives on the
    Sonarr auto import path.
    """

    values = _SCHEMAS["sonarr"].component("QualitySource").get("enum")
    assert is_json_list(values)
    schema_values = {value for value in values if isinstance(value, str)}
    assert len(schema_values) == len(values), "non-string entries in the schema enum"
    assert {member.value for member in QualitySource} == schema_values
