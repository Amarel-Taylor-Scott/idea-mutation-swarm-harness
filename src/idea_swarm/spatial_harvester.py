"""Domain-agnostic geo-scoped regional event, hazard, disaster, fire, and municipal public-record harvester."""

from __future__ import annotations

import copy
import datetime
import json
import re
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

from .canonical import content_sha256

BAD_ASCII_RE = re.compile(r"[^\x20-\x7e]")
SPACE_RE = re.compile(r"\s+")


class SpatialScopeHarvester:
    """
    Universal geo-scoped intelligence harvester normalizing live public .gov and municipal open-data
    streams (weather alerts, wildfires/natural disasters, seismic events, federal disaster declarations,
    municipal building permits, and fire incident logs) into deduplicated, Trust-Zone-safe Org Brain bits.
    """

    def __init__(self, grid_spec: Dict[str, Any]) -> None:
        self.spec = copy.deepcopy(grid_spec)
        self.params: Dict[str, int] = {}
        for key, axis in (self.spec.get("parameters") or {}).items():
            val = int(axis["active"])
            self.params[key] = max(int(axis["low"]), min(int(axis["high"]), val))
        self.streams: List[Dict[str, Any]] = list(self.spec.get("public_spatial_streams") or [])

    @classmethod
    def from_file(cls, path: Path) -> "SpatialScopeHarvester":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def get_param(self, key: str) -> int:
        return int(self.params[key])

    def _clean(self, raw: Any, limit: int) -> str:
        s = str(raw or "").replace("\u2014", " - ").replace("\u2013", "-")
        s = BAD_ASCII_RE.sub(" ", s)
        return SPACE_RE.sub(" ", s).strip()[:limit]

    def _build_bit(
        self,
        stream_id: str,
        category: str,
        region_code: str,
        locality: str,
        title: str,
        summary_text: str,
        link: str,
        severity_0_100: int,
        event_date: str,
        extra_attrs: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        today = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
        at_day = event_date[: len("YYYY-MM-DD")] if len(str(event_date)) >= len("YYYY-MM-DD") else today
        fp = content_sha256(
            {"stream": stream_id, "region": region_code, "locality": locality, "title": title, "at": at_day},
            self.get_param("hash_prefix_len"),
        )
        sev = max(0, min(self.get_param("score_scale_max"), int(severity_0_100)))
        attrs: Dict[str, Dict[str, Any]] = {
            "geo_region": {"value": self._clean(region_code or "GLOBAL", self.get_param("title_max_chars"))},
            "geo_locality": {"value": self._clean(locality or "regional", self.get_param("title_max_chars"))},
            "event_stream": {"value": self._clean(category, self.get_param("title_max_chars"))},
            "severity_0_100": {"value": sev},
            "source_fingerprint": {"value": fp},
        }
        for k, v in (extra_attrs or {}).items():
            if v:
                attrs[k] = {"value": self._clean(v, self.get_param("short_max_chars"))}

        reg_clean = self._clean(region_code or "regional", self.get_param("short_max_chars"))
        loc_clean = self._clean(locality or "area", self.get_param("short_max_chars"))
        cat_words = category.replace("_", " ")
        return {
            "id": f"geo-{stream_id}-{fp}",
            "title": self._clean(title, self.get_param("title_max_chars")),
            "text": self._clean(summary_text, self.get_param("text_max_chars")),
            "short": self._clean(summary_text, self.get_param("short_max_chars")),
            "link": link,
            "kind": "event",
            "topic": "regional-intelligence",
            "level": self.get_param("default_bit_confidence"),
            "at": at_day if ("-" in at_day and len(at_day) == len("YYYY-MM-DD")) else today,
            "by": "spatial-scope-harvester",
            "categories": ["regional-intelligence", category, "public-records"],
            "labels": [
                self._clean(x, self.get_param("short_max_chars")).lower()
                for x in [category.replace("_", "-"), reg_clean.lower(), "regional", "geo-intel", stream_id.replace("_", "-")]
                if x
            ],
            "attributes": attrs,
            "asked_as": [
                self._clean(f"{loc_clean} {reg_clean} {cat_words} active updates", self.get_param("short_max_chars")),
                self._clean(f"regional {cat_words} alerts and public records for {reg_clean}", self.get_param("short_max_chars")),
            ],
        }

    def normalize_stream_payload(self, stream_cfg: Dict[str, Any], payload: Any) -> List[Dict[str, Any]]:
        """Normalize raw JSON responses from NWS, NASA EONET, USGS, OpenFEMA, or municipal SODA APIs."""
        sid = str(stream_cfg["stream_id"])
        cat = str(stream_cfg["category"])
        home = str(stream_cfg["primary_home"])
        cap = self.get_param("max_events_per_stream")
        out: List[Dict[str, Any]] = []

        if sid == "nws_weather_alerts" and isinstance(payload, dict):
            for feat in (payload.get("features") or [])[:cap]:
                p = feat.get("properties") or {}
                event = str(p.get("event") or "Weather Alert")
                area = str(p.get("areaDesc") or "US")
                sev_word = str(p.get("severity") or "Severe").lower()
                sev = self.get_param("default_severity_extreme") if sev_word == "extreme" else self.get_param("default_severity_severe")
                headline = str(p.get("headline") or f"{event} for {area}")
                desc = str(p.get("description") or headline)
                sent = str(p.get("sent") or "")
                region = str((p.get("geocode") or {}).get("UGC", ["US"])[0])[: len("XX")]
                region_code = f"US-{region}" if region.isalpha() else "US"
                out.append(
                    self._build_bit(
                        sid,
                        cat,
                        region_code,
                        area.split(";")[0].strip(),
                        f"NWS {event}: {area.split(';')[0].strip()}",
                        f"{headline}. Effective area: {area}. {desc}",
                        home,
                        sev,
                        sent,
                        {"nws_severity": sev_word, "urgency": str(p.get("urgency") or "")},
                    )
                )
        elif sid == "nasa_eonet_events" and isinstance(payload, dict):
            for ev in (payload.get("events") or [])[:cap]:
                title = str(ev.get("title") or "Natural Event")
                cats = [str(c.get("title") or "") for c in (ev.get("categories") or [])]
                geoms = ev.get("geometry") or []
                ev_date = str(geoms[0].get("date") or "") if geoms else ""
                coords = str(geoms[0].get("coordinates") or "") if geoms else ""
                srcs = [str(s.get("url") or "") for s in (ev.get("sources") or []) if str(s.get("url") or "").startswith("https://")]
                link = srcs[0] if srcs else home
                out.append(
                    self._build_bit(
                        sid,
                        cat,
                        "GLOBAL",
                        title,
                        f"NASA EONET Active Event: {title}",
                        f"Live NASA EONET open natural event ({', '.join(cats) or 'hazard'}): {title}. Coordinates: {coords}. Tracked via official EONET feed.",
                        link,
                        self.get_param("default_severity_severe"),
                        ev_date,
                        {"eonet_categories": ", ".join(cats), "coordinates": coords},
                    )
                )
        elif sid == "usgs_seismic_events" and isinstance(payload, dict):
            for feat in (payload.get("features") or [])[:cap]:
                p = feat.get("properties") or {}
                title = str(p.get("title") or "Seismic Event")
                place = str(p.get("place") or "Regional")
                mag = float(p.get("mag") or 0.0)
                sev = self.get_param("mag_base_severity") + int(round(mag * float(self.get_param("mag_scale_factor"))))
                url = str(p.get("url") or home)
                if not url.startswith("https://"):
                    url = home
                out.append(
                    self._build_bit(
                        sid,
                        cat,
                        "GLOBAL",
                        place,
                        f"USGS Earthquake: {title}",
                        f"USGS recorded seismic event {title} near {place} (magnitude {mag}, status {p.get('status')}). Official hazard event feed.",
                        url,
                        sev,
                        "",
                        {"magnitude": str(mag), "usgs_status": str(p.get("status") or "")},
                    )
                )
        elif sid == "openfema_disasters" and isinstance(payload, dict):
            seen_decl = set()
            for row in payload.get("DisasterDeclarationsSummaries") or []:
                dnum = str(row.get("disasterNumber") or "")
                st = str(row.get("state") or "US")
                if (dnum, st) in seen_decl:
                    continue
                seen_decl.add((dnum, st))
                itype = str(row.get("incidentType") or "Disaster")
                dtitle = str(row.get("declarationTitle") or itype)
                ddate = str(row.get("declarationDate") or "")
                area = str(row.get("designatedArea") or st)
                out.append(
                    self._build_bit(
                        sid,
                        cat,
                        f"US-{st}",
                        area,
                        f"FEMA Declaration #{dnum} ({st}): {dtitle}",
                        f"Official OpenFEMA federal disaster declaration #{dnum} in {st} ({area}): {dtitle} ({itype}), declared {ddate[:len('YYYY-MM-DD')]}.",
                        home,
                        self.get_param("default_severity_extreme"),
                        ddate,
                        {"disaster_number": dnum, "incident_type": itype},
                    )
                )
                if len(out) >= cap:
                    break
        elif isinstance(stream_cfg.get("row_mapping"), dict):
            mapping = stream_cfg["row_mapping"]
            rows_key = str(mapping.get("rows_key") or "")
            raw_rows = payload.get(rows_key) if (rows_key and isinstance(payload, dict)) else payload
            if isinstance(raw_rows, list):
                reg = str(stream_cfg.get("region_code") or "US")
                loc = str(stream_cfg.get("locality") or "Regional")
                prefix = str(mapping.get("title_prefix") or f"{loc} Record")
                sev_param = str(mapping.get("severity_param") or "default_severity_informational")
                sev_val = self.get_param(sev_param) if sev_param in self.params else self.get_param("default_severity_informational")

                def pick_first(row_obj: Dict[str, Any], keys: List[str], fallback: str = "") -> str:
                    for k in keys:
                        val = row_obj.get(k)
                        if val is not None and str(val).strip():
                            return str(val).strip()
                    return fallback

                for row in raw_rows[:cap]:
                    if not isinstance(row, dict):
                        continue
                    rid = pick_first(row, list(mapping.get("id_keys") or []), "rec")
                    rtype = pick_first(row, list(mapping.get("type_keys") or []), cat.replace("_", " "))
                    raddr = pick_first(row, list(mapping.get("addr_keys") or []), loc)
                    rdesc = pick_first(row, list(mapping.get("desc_keys") or []), rtype)
                    rdate = pick_first(row, list(mapping.get("date_keys") or []), "")
                    extras = {
                        str(k): str(row.get(k)).strip()
                        for k in (mapping.get("extra_keys") or [])
                        if row.get(k) is not None and str(row.get(k)).strip()
                    }
                    extras["record_identifier"] = rid
                    out.append(
                        self._build_bit(
                            sid,
                            cat,
                            reg,
                            loc,
                            f"{prefix} {rid}: {rtype}",
                            f"{stream_cfg.get('provider') or loc} record {rid} ({rtype}) at {raddr}: {rdesc}.",
                            home,
                            sev_val,
                            rdate,
                            extras,
                        )
                    )
        elif isinstance(payload, list):
            reg = str(stream_cfg.get("region_code") or "US")
            loc = str(stream_cfg.get("locality") or "Municipal")
            for row in payload[:cap]:
                if sid == "municipal_permits_chi":
                    pnum = str(row.get("permit_") or row.get("id") or "permit")
                    ptype = str(row.get("permit_type") or "BUILDING PERMIT")
                    pstat = str(row.get("permit_status") or "")
                    wdesc = str(row.get("work_description") or ptype)
                    idate = str(row.get("issue_date") or "")
                    out.append(
                        self._build_bit(
                            sid,
                            cat,
                            reg,
                            loc,
                            f"Chicago Permit {pnum}: {ptype}",
                            f"City of Chicago open building permit {pnum} ({ptype}, status {pstat}): {wdesc}. Issued {idate[:len('YYYY-MM-DD')]}.",
                            home,
                            self.get_param("default_severity_informational"),
                            idate,
                            {"permit_number": pnum, "permit_status": pstat},
                        )
                    )
                elif sid == "municipal_permits_nyc":
                    jnum = str(row.get("job_filing_number") or "dob")
                    boro = str(row.get("borough") or loc)
                    street = f"{row.get('house_no', '')} {row.get('street_name', '')}".strip()
                    wtype = str(row.get("work_type") or row.get("filing_reason") or "DOB Permit")
                    idate = str(row.get("issued_date") or "")
                    out.append(
                        self._build_bit(
                            sid,
                            cat,
                            reg,
                            boro,
                            f"NYC DOB Permit {jnum} ({boro}): {wtype}",
                            f"NYC Department of Buildings permit {jnum} in {boro} at {street} (lot {row.get('lot', '')}): {wtype}.",
                            home,
                            self.get_param("default_severity_informational"),
                            idate,
                            {"borough": boro, "job_filing_number": jnum},
                        )
                    )
                elif sid == "municipal_fire_sf":
                    inum = str(row.get("incident_number") or row.get("id") or "fire")
                    addr = str(row.get("address") or loc)
                    idate = str(row.get("incident_date") or "")
                    sit = str(row.get("primary_situation") or "Fire Incident")
                    out.append(
                        self._build_bit(
                            sid,
                            cat,
                            reg,
                            loc,
                            f"SF Fire Incident {inum}: {sit}",
                            f"San Francisco municipal fire incident {inum} near {addr} on {idate[:len('YYYY-MM-DD')]}: {sit}.",
                            home,
                            self.get_param("default_severity_moderate"),
                            idate,
                            {"incident_number": inum, "primary_situation": sit},
                        )
                    )
                elif sid == "municipal_permits_sea":
                    pnum = str(row.get("permitnum") or "sea")
                    pcls = str(row.get("permittypedesc") or row.get("permitclass") or "Building Permit")
                    desc = str(row.get("description") or pcls)
                    stat = str(row.get("statuscurrent") or "")
                    out.append(
                        self._build_bit(
                            sid, cat, reg, loc,
                            f"Seattle Permit {pnum}: {pcls}",
                            f"City of Seattle building permit {pnum} ({pcls}, status {stat}): {desc}.",
                            home, self.get_param("default_severity_informational"), "",
                            {"permit_number": pnum, "permit_status": stat},
                        )
                    )
                elif sid == "municipal_permits_aus":
                    pnum = str(row.get("permit_number") or "aus")
                    ptyp = str(row.get("permit_type_desc") or row.get("work_class") or "Construction Permit")
                    ploc = str(row.get("permit_location") or loc)
                    desc = str(row.get("description") or ptyp)
                    out.append(
                        self._build_bit(
                            sid, cat, reg, loc,
                            f"Austin Permit {pnum}: {ptyp}",
                            f"City of Austin construction permit {pnum} ({ptyp}) at {ploc}: {desc}.",
                            home, self.get_param("default_severity_informational"), "",
                            {"permit_number": pnum, "work_class": str(row.get("work_class") or "")},
                        )
                    )
                elif sid == "municipal_permits_la":
                    pnum = str(row.get("permit_nbr") or "la")
                    addr = str(row.get("primary_address") or loc)
                    apn = str(row.get("apn") or "")
                    zone = str(row.get("zone") or "")
                    out.append(
                        self._build_bit(
                            sid, cat, reg, loc,
                            f"Los Angeles LADBS Permit {pnum} (Zone {zone or 'N/A'})",
                            f"Los Angeles Building & Safety permit {pnum} at {addr} (zip {row.get('zip_code', '')}, parcel APN {apn}, zone {zone}).",
                            home, self.get_param("default_severity_informational"), "",
                            {"permit_number": pnum, "parcel_apn": apn, "zone": zone},
                        )
                    )
                elif sid == "municipal_permits_dal":
                    pnum = str(row.get("permit_number") or "dal")
                    ptyp = str(row.get("permit_type") or "Inspection Permit")
                    val = str(row.get("value") or "")
                    desc = str(row.get("work_description") or ptyp)
                    idate = str(row.get("issued_date") or "")
                    out.append(
                        self._build_bit(
                            sid, cat, reg, loc,
                            f"Dallas Permit {pnum}: {ptyp}",
                            f"City of Dallas permit {pnum} ({ptyp}, valuation {val}, land use {row.get('land_use', '')}): {desc}.",
                            home, self.get_param("default_severity_informational"), idate,
                            {"permit_number": pnum, "valuation": val},
                        )
                    )
        return out

    def harvest_live(self, stream_ids: Optional[List[str]] = None) -> Dict[str, Any]:
        """Fetch and normalize real-time public regional streams over HTTPS."""
        ua = {"User-Agent": "TeleionLabs-SpatialHarvester/1.0 (ops@teleionlabs.com)", "Accept": "application/json"}
        timeout_s = self.get_param("http_timeout_seconds")
        all_bits: List[Dict[str, Any]] = []
        stream_stats: Dict[str, Any] = {}
        for cfg in self.streams:
            sid = str(cfg["stream_id"])
            if stream_ids and sid not in stream_ids:
                continue
            try:
                req = urllib.request.Request(str(cfg["endpoint"]), headers=ua)
                with urllib.request.urlopen(req, timeout=timeout_s) as r:
                    raw = json.loads(r.read().decode("utf-8"))
                bits = self.normalize_stream_payload(cfg, raw)
                all_bits.extend(bits)
                stream_stats[sid] = {"ok": True, "count": len(bits)}
            except Exception as exc:
                stream_stats[sid] = {"ok": False, "error": str(exc)}
        return {"total_bits": len(all_bits), "streams": stream_stats, "bits": all_bits}
