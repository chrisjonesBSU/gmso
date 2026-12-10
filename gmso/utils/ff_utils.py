"""Utility module for validating GMSO forcefield XML files."""

import os
import re

from lxml import etree

from gmso.exceptions import (
    ForceFieldParseError,
    MissingAtomTypesError,
    MixedClassAndTypesError,
)

__all__ = ["validate"]


def _get_member_types(tag):
    """Return the types of the members, handle wildcards."""
    at1 = tag.attrib.get("type1")
    at2 = tag.attrib.get("type2")
    at3 = tag.attrib.get("type3")
    at4 = tag.attrib.get("type4")
    at5 = tag.attrib.get("type5")

    member_types = filter(lambda x: x is not None, [at1, at2, at3, at4, at5])
    member_types = ["*" if mem_type == "" else mem_type for mem_type in member_types]
    return member_types or None


def _get_member_classes(tag):
    """Return the classes of the members, handle wildcards."""
    at1 = tag.attrib.get("class1")
    at2 = tag.attrib.get("class2")
    at3 = tag.attrib.get("class3")
    at4 = tag.attrib.get("class4")
    at5 = tag.attrib.get("class5")

    member_classes = filter(lambda x: x is not None, [at1, at2, at3, at4, at5])
    member_classes = [
        "*" if mem_type == "" else mem_type for mem_type in member_classes
    ]

    return member_classes or None


def validate(gmso_xml_or_etree, strict=True, greedy=True):
    """Validate the gmso XML file or etree.ElementTree.

    This function validates the given gmso XML file or etree.ElementTree object
    against the gmso XML schema and optionally provide additional validation in
    strict mode.

    Parameters
    ----------
    gmso_xml_or_etree: str, pathlib.Path, etree.ElementTree
        The XML file to perform validation for
    strict: bool, default=True
        If true, perform a strict validation which includes:
            1. Check if all the atom_types/classes for individual entries
             in the `BondTypes`, `AngleTypes`, `DihedralTypes` section are
             found in the entries of the `AtomTypes` section
    greedy: bool, default=False
        If true, report all the mismatches that were found in the strict
        validation else fail in the first mismatch

    Notes
    -----
    `greedy` is only used when `strict` is True.

    See Also
    --------
    _validate_schema
        Validates a xml file or etree.ElementTree with a reference schema

    Raises
    ------
    MissingAtomTypesError
        If `strict` is True and all the atom_types/classes for individual entries
        in the `BondTypes`, `AngleTypes`, `DihedralTypes` section are found in
        the entries of the `AtomTypes` section
    """
    ff_etree = _validate_schema(xml_path_or_etree=gmso_xml_or_etree)
    _assert_membertype_class_exclusivity(ff_etree)
    if strict:
        missing = _find_missing_atom_types_or_classes(ff_etree, greedy=greedy)
        if missing:
            raise MissingAtomTypesError(
                f"Atom types/classes {missing} are missing in the AtomTypes "
                f"section but present in the BondTypes/AngleTypes/DihedralTypes "
                f"section of the ForceField XML file. If this behavior is intended, "
                f"please disable this check by setting strict=False."
            )


def _assert_membertype_class_exclusivity(root):
    """Check if there's a criss-cross between type and class in Bonded Potentials."""
    for idx, potential_tag in enumerate(
        ["BondType", "AngleType", "DihedralType", "ImproperType"], start=2
    ):
        potential_iter = root.iterfind(f".//{potential_tag}")
        for potential in potential_iter:
            if potential_tag == "ImproperType":
                iter_end_idx = idx
            else:
                iter_end_idx = idx + 1
            types_and_classes = (
                (
                    potential.attrib.get(f"type{j}"),
                    potential.attrib.get(f"class{j}"),
                )
                for j in range(1, iter_end_idx)
            )
            error_msg = (
                f"{potential_tag} {potential.attrib['name']} has a mix "
                f"of atom type and atom classes "
                f"which is not allowed, please use uniform attributes.\n"
                f"{etree.tostring(potential, encoding='utf-8', pretty_print=True).decode()}"
            )

            types, classes = zip(*types_and_classes)
            if any(types) and any(classes):
                raise MixedClassAndTypesError(error_msg)


def _split_member_identifier(tag):
    """Return the members of a ``types="A~B"`` or ``classes="A-B"`` attribute."""
    identifier = tag.attrib.get("types") or tag.attrib.get("classes") or ""
    return [member for member in re.split(r"[~\-=#:]+", identifier) if member]


def _find_missing_atom_types_or_classes(ff_etree, greedy=False):
    """Iterate through the forcefield tree and find any missing atomtypes or classes."""
    atom_types_iter = ff_etree.iterfind(".//AtomType")
    atom_types_and_classes = set()
    for atom_type in atom_types_iter:
        if atom_type.attrib.get("name"):
            atom_types_and_classes.add(atom_type.attrib["name"])
        if atom_type.attrib.get("atomclass"):
            atom_types_and_classes.add(atom_type.attrib["atomclass"])

    remaining_potentials = [
        ff_etree.iterfind(".//BondType"),
        ff_etree.iterfind(".//BondType"),
        ff_etree.iterfind(".//AngleType"),
        ff_etree.iterfind(".//DihedralType"),
    ]
    member_types_or_classes = set()

    # ToDo: This should be made a wildcard, stored globally
    if "*" not in atom_types_and_classes:
        atom_types_and_classes.add("*")

    for potentials_type in remaining_potentials:
        for potential_type in potentials_type:
            types_or_classes = (
                _get_member_types(potential_type)
                or _get_member_classes(potential_type)
                or _split_member_identifier(potential_type)
            )
            for type_or_class in types_or_classes:
                member_types_or_classes.add(type_or_class)

    missing = []
    for type_or_class in member_types_or_classes:
        if type_or_class not in atom_types_and_classes:
            missing.append(type_or_class)
            if missing and greedy:
                break

    return missing


def _validate_schema(xml_path_or_etree, schema=None):
    """Validate a given xml file or etree.ElementTree with a reference schema."""
    if schema is None:
        schema_path = os.path.join(
            os.path.split(os.path.abspath(__file__))[0], "schema", "ff-gmso.xsd"
        )
        xml_doc = etree.parse(schema_path)
        xml_schema = etree.XMLSchema(xml_doc)
    else:
        xml_schema = schema

    ff_xml = xml_path_or_etree
    if not isinstance(xml_path_or_etree, etree._ElementTree):
        ff_xml = etree.parse(xml_path_or_etree)
    try:
        xml_schema.assertValid(ff_xml)
    except etree.DocumentInvalid as ex:
        message = ex.error_log.last_error.message
        line = ex.error_log.last_error.line
        # rewrite error message for constraint violation
        if ex.error_log.last_error.type_name == "SCHEMAV_CVC_IDC":
            raise ForceFieldParseError(message, line)
    return ff_xml
