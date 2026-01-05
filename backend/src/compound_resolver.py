import functools
from typing import Dict, Optional
from urllib.parse import quote_plus

import requests
from rdkit import Chem

PUBCHEM_BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
PROPERTIES = "CanonicalSMILES,IUPACName,MolecularFormula,MolecularWeight,CID"
TIMEOUT_SECONDS = 6


class CompoundResolutionError(Exception):
    """Raised when a user supplied compound cannot be mapped to a structure."""


def _canonicalize_smiles(candidate: str) -> Optional[str]:
    """Return canonical SMILES when the input already is a valid SMILES."""
    try:
        mol = Chem.MolFromSmiles(candidate)
        if mol is None:
            return None
        return Chem.MolToSmiles(mol, canonical=True)
    except Exception:
        return None


@functools.lru_cache(maxsize=256)
def _query_pubchem_properties(query: str) -> Optional[Dict[str, str]]:
    """Retrieve core compound properties from PubChem using a fuzzy name search."""
    encoded = quote_plus(query)
    url = f"{PUBCHEM_BASE}/compound/name/{encoded}/property/{PROPERTIES}/JSON"
    try:
        response = requests.get(url, timeout=TIMEOUT_SECONDS)
        response.raise_for_status()
        data = response.json()
        props = data.get("PropertyTable", {}).get("Properties", [])
        return props[0] if props else None
    except (requests.RequestException, ValueError, KeyError):
        return None


def resolve_compound(user_input: str) -> Dict[str, Optional[str]]:
    """Resolve free-form user text into a canonical SMILES representation."""
    normalized = user_input.strip()
    if not normalized:
        raise CompoundResolutionError("No compound information provided.")

    smiles = _canonicalize_smiles(normalized)
    if smiles:
        return {
            "original_input": normalized,
            "smiles": smiles,
            "display_name": normalized,
            "source": "user_smiles",
            "cid": None,
            "iupac_name": None,
            "molecular_formula": None,
            "molecular_weight": None,
            "confidence": "high",
        }

    pubchem_props = _query_pubchem_properties(normalized)
    if pubchem_props and pubchem_props.get("CanonicalSMILES"):
        display_name = pubchem_props.get("IUPACName") or normalized.title()
        return {
            "original_input": normalized,
            "smiles": pubchem_props.get("CanonicalSMILES"),
            "display_name": display_name,
            "source": "pubchem",
            "cid": str(pubchem_props.get("CID")) if pubchem_props.get("CID") else None,
            "iupac_name": pubchem_props.get("IUPACName"),
            "molecular_formula": pubchem_props.get("MolecularFormula"),
            "molecular_weight": pubchem_props.get("MolecularWeight"),
            "confidence": "medium",
        }

    raise CompoundResolutionError(
        "Unable to map the supplied description to a structure via SMILES or PubChem."
    )
