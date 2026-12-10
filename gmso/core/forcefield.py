"""Module for working with GMSO forcefields."""

import copy
import itertools
import logging
from collections.abc import Iterable
from pathlib import Path

from lxml import etree

from gmso.core.element import element_by_symbol
from gmso.utils._constants import FF_TOKENS_SEPARATOR
from gmso.utils.connectivity import (
    connection_identifier_to_string,
    yield_connection_identifiers,
)
from gmso.utils.misc import (
    improper_equivalents_string_identifier,
    reverse_string_identifier,
    validate_type,
)

logger = logging.getLogger(__name__)


def _group_by_expression(potential_types):
    """Group a dictionary of potentials by their expression."""
    expr_group = {}

    for potential in potential_types:
        potential_type = potential_types[potential]
        atom_types_list = expr_group.get(str(potential_type.expression), [])
        atom_types_list.append(potential_type)
        expr_group[str(potential_type.expression)] = atom_types_list

    return expr_group


def _group_vtype_by_expression(potential_types):
    """Group a dictionary of virtual potentials by their expression."""
    expr_group = {}

    for potential in potential_types:
        potential_type = potential_types[potential]
        key = (
            str(potential_type.virtual_potential.expression),
            str(potential_type.virtual_position.expression),
        )
        atom_types_list = expr_group.get(key, [])
        atom_types_list.append(potential_type)
        expr_group[key] = atom_types_list

    return expr_group


class ForceField:
    """A generic implementation of the forcefield class.

    The ForceField class is one of the core data structures in gmso, which is
    used to hold a collection of gmso.core.Potential subclass objects along with some
    metadata to represent a forcefield. The forcefield object can be applied
    to any gmso.Topology which has effects on its Sites, Bonds, Angles and Dihedrals.

    Parameters
    ----------
    xml_loc : str or pathlib.Path, optional
        Path to a Foyer or GMSO forcefield XML file, a name registered with
        ``gmso.forcefield_xml.FoyerFFs().register_custom_forcefield``, or the
        name of a forcefield bundled with Foyer, such as ``"oplsaa"``.
    strict: bool, default=False
        For GMSO XML, also check that every atom type or class used by a bonded
        type is defined in the AtomTypes section
    greedy: bool, default=True
        If True, when using strict mode, fail on the first error/mismatch

    Attributes
    ----------
    name : str
        Name of the forcefield
    version : str
        Version of the forcefield
    atom_types : dict
        A collection of atom types in the forcefield
    bond_types : dict
        A collection of bond types in the forcefield
    angle_types : dict
        A collection of angle types in the forcefield
    dihedral_types : dict
        A collection of dihedral types in the forcefield
    units : dict
        A collection of unyt.Unit objects used in the forcefield
    scaling_factors : dict
        A collection of scaling factors used in the forcefield

    See Also
    --------
    gmso.forcefield_xml.load_forcefield_xml
        Function that loads the forcefield XML
    gmso.utils.ff_utils.validate
        Function to validate the gmso XML file

    """

    def __init__(self, xml_loc=None, strict=False, greedy=True):
        if xml_loc is not None:
            from gmso.forcefield_xml import load_forcefield_xml

            ff = load_forcefield_xml(xml_loc, strict=strict, greedy=greedy)
            self.name = ff.name
            self.version = ff.version
            self.atom_types = ff.atom_types
            self.bond_types = ff.bond_types
            self.angle_types = ff.angle_types
            self.dihedral_types = ff.dihedral_types
            self.improper_types = ff.improper_types
            self.virtual_types = ff.virtual_types
            self.pairpotential_types = ff.pairpotential_types
            self.scaling_factors = ff.scaling_factors
            self.combining_rule = ff.combining_rule
            self.units = ff.units
        else:
            self.name = "ForceField"
            self.version = "1.0.0"
            self.atom_types = {}
            self.bond_types = {}
            self.angle_types = {}
            self.dihedral_types = {}
            self.improper_types = {}
            self.virtual_types = {}
            self.pairpotential_types = {}
            self.scaling_factors = {}
            self.combining_rule = "geometric"
            self.units = {}

    @property
    def non_element_types(self):
        """Get the non-element types in the ForceField."""
        non_element_types = set()

        for atom_type in self.atom_types.values():
            element_symbol = atom_type.get_tag(
                "element"
            )  # TODO: Should we make this a first class citizen?
            if element_symbol:
                element = element_by_symbol(element_symbol)
                non_element_types.add(element_symbol) if not element else None

        return non_element_types

    @property
    def atom_class_groups(self):
        """Return a dictionary of atomClasses in the Forcefield."""
        atom_types = self.atom_types.values()
        atomclass_dict = {}
        for atom_type in atom_types:
            if atom_type.atomclass is not None:
                atomclass_group = atomclass_dict.get(atom_type.atomclass, [])
                atomclass_group.append(atom_type)
                atomclass_dict[atom_type.atomclass] = atomclass_group
        return atomclass_dict

    def group_atom_types_by_expression(self):
        """Return all AtomTypes in this ForceField with grouped by expression.

        See Also
        --------
        _group_by_expression
            Groups a dictionary of gmso.ParametricPotentials by their expression

        Returns
        -------
        dict
            A dictionary where the key, value -> expression, list of atom_types with that expression
        """
        return _group_by_expression(self.atom_types)

    def group_bond_types_by_expression(self):
        """Return all BondTypes in this ForceField with grouped by expression.

        See Also
        --------
        _group_by_expression
            Groups a dictionary of gmso.ParametricPotentials by their expression

        Returns
        -------
        dict
            A dictionary where the key, value -> expression, list of BondTypes with that expression
        """
        return _group_by_expression(self.bond_types)

    def group_angle_types_by_expression(self):
        """Return all AngleTypes in this ForceField with grouped by expression.

        See Also
        --------
        _group_by_expression
            Groups a dictionary of gmso.ParametricPotentials by their expression

        Returns
        -------
        dict
            A dictionary where the key, value -> expression, list of AngleTypes with that expression
        """
        return _group_by_expression(self.angle_types)

    def group_dihedral_types_by_expression(self):
        """Return all DihedralTypes in this ForceField with grouped by expression.

        See Also
        --------
        _group_by_expression
            Groups a dictionary of gmso.ParametricPotentials by their expression

        Returns
        -------
        dict
            A dictionary where the key, value -> expression, list of DihedralTypes with that expression
        """
        return _group_by_expression(self.dihedral_types)

    def group_improper_types_by_expression(self):
        """Return all ImproperTypes in this ForceField with grouped by expression.

        See Also
        --------
        _group_by_expression
            Groups a dictionary of gmso.ParametricPotentials by their expression

        Returns
        -------
        dict
            A dictionary where the key, value -> expression, list of ImproperTypes with that expression
        """
        return _group_by_expression(self.improper_types)

    def group_pairpotential_types_by_expression(self):
        """Return all PairPotentialTypes in this ForceField with grouped by expression

        See Also
        --------
        _group_by_expression
            Groups a dictionary of gmso.ParametricPotentials by their expression

        Returns
        -------
        dict
            A dictionary where the key, value -> expression, list of PairPotentialTypes with that expression
        """
        return _group_by_expression(self.pairpotential_types)

    def group_virtual_types_by_expression(self):
        """Return all VirtualTypes in this ForceField with grouped by expression.

        See Also
        --------
        _group_by_expression
            Groups a dictionary of gmso.ParametricPotentials by their expression

        Returns
        -------
        dict
            A dictionary where the key, value -> expression, list of VirtualTypes with that expression
        """
        return _group_vtype_by_expression(self.virtual_types)

    def get_potential(self, group, key, exact_match=False):
        """Return a specific potential by key in this ForceField.

        Parameters
        ----------
        group:  {'atom_type', 'bond_type', 'angle_type', 'dihedral_type', 'improper_type', 'virtual_type'}
            The potential group to perform this search on
        key: str (for atom type) or list of str (for connection types)
            The key to lookup for this potential group
        exact_match : bool, default=False
            If False, use wildcard matching to check for valid matches in the forcefield.

        Returns
        -------
        gmso.ParametricPotential
            The parametric potential requested

        Raises
        ------
        MissingPotentialError
            When the potential specified by `key` is not found in the ForceField
            potential group `group`
        """
        group = group.lower()

        potential_extractors = {
            "atom_type": self._get_atom_type,
            "bond_type": self._get_bond_type,
            "angle_type": self._get_angle_type,
            "dihedral_type": self._get_dihedral_type,
            "improper_type": self._get_improper_type,
            "virtual_type": self._get_virtual_type,
        }

        if group not in potential_extractors:
            raise ValueError(f"Cannot get potential for {group}")

        validate_type(
            ([key] if isinstance(key, str) or not isinstance(key, Iterable) else key),
            str,
        )

        if group == "atom_type":
            return potential_extractors[group](key)
        return potential_extractors[group](
            key,
            exact_match=exact_match,
        )

    def get_parameters(self, group, key, exact_match=False, copy=False):
        """Return parameters for a specific potential by key in this ForceField.

        This function uses the `get_potential` function to get Parameters

        See Also
        --------
        gmso.ForceField.get_potential
            Get specific potential/parameters from a forcefield potential group by key
        """
        potential = self.get_potential(group, key, exact_match=exact_match)
        if potential is None:
            return None
        if group == "atom_type":
            return potential.get_parameters(copy=copy)
        return potential[0].get_parameters(copy=copy)

    def _get_atom_type(self, atom_type):
        """Get a particular atom_type with given `atom_type` from this ForceField."""
        if isinstance(atom_type, list):
            atom_type = atom_type[0]

        return self.atom_types.get(atom_type)

    def _get_bond_type(self, identifier, exact_match=False):
        """Get a particular bond_type between `atom_types` from this ForceField."""
        if isinstance(identifier, str):
            forward = identifier
            reverse = reverse_string_identifier(forward)
        else:
            if len(identifier) == 2:  # add wildcard bond
                identifier.append("~")
            elif len(identifier) != 3:
                raise ValueError(
                    f"BondType potential can only "
                    f"be extracted for two atoms. Provided {len(identifier)}"
                )
            forward = connection_identifier_to_string(identifier)
            reverse = connection_identifier_to_string(
                list(reversed(identifier[:2])) + [identifier[2]]
            )
        if forward in self.bond_types:
            return self.bond_types[forward], (0, 1)
        if reverse in self.bond_types:
            return self.bond_types[reverse], (1, 0)

        if exact_match:
            return None

        # try matching if exact_match is False
        masked_forward = yield_connection_identifiers(forward)
        masked_reverse = yield_connection_identifiers(reverse)
        for mask_for, mask_rev in zip(masked_forward, masked_reverse):
            if mask_for in self.bond_types:
                return self.bond_types[mask_for], (0, 1)
            elif mask_rev in self.bond_types:
                return self.bond_types[mask_rev], (1, 0)
        return None  # return no match

    def _get_angle_type(self, identifier, exact_match=False):
        """Get a particular angle_type between `atom_types` from this ForceField."""
        if isinstance(identifier, str):
            forward = identifier
            reverse = reverse_string_identifier(forward)
        else:
            if len(identifier) == 3:
                identifier = list(identifier)
                identifier.append("~")
                identifier.append("~")
            elif len(identifier) != 5:
                raise ValueError(
                    f"AngleType potential can only "
                    f"be extracted for three atoms. Provided {len(identifier)}"
                )
            forward = connection_identifier_to_string(identifier)
            reverse = connection_identifier_to_string(
                list(reversed(identifier[:3])) + list(reversed(identifier[3:]))
            )

        if forward in self.angle_types:
            return self.angle_types[forward], (0, 1, 2)
        if reverse in self.angle_types:
            return self.angle_types[reverse], (2, 1, 0)

        if exact_match:
            return None
        # try matching if exact_match is False
        masked_forward = yield_connection_identifiers(forward)
        masked_reverse = yield_connection_identifiers(reverse)
        for mask_for, mask_rev in zip(masked_forward, masked_reverse):
            if mask_for in self.angle_types:
                return self.angle_types[mask_for], (0, 1, 2)
            elif mask_rev in self.angle_types:
                return self.angle_types[mask_rev], (2, 1, 0)
        return None  # return no match

    def _get_dihedral_type(self, identifier, exact_match=False):
        """Get a particular dihedral_type between `atom_types` from this ForceField."""
        if isinstance(identifier, str):
            forward = identifier
            reverse = reverse_string_identifier(forward)
        else:
            if len(identifier) == 4:
                identifier.append("~")
                identifier.append("~")
                identifier.append("~")
            elif len(identifier) != 7:
                raise ValueError(
                    f"DihedralType potential can only "
                    f"be extracted for four atoms and three bonds. Provided {len(identifier)}"
                )
            forward = connection_identifier_to_string(identifier)
            reverse = connection_identifier_to_string(
                list(reversed(identifier[:4])) + list(reversed(identifier[4:]))
            )

        if forward in self.dihedral_types:
            return self.dihedral_types[forward], (0, 1, 2, 3)
        if reverse in self.dihedral_types:
            return self.dihedral_types[reverse], (3, 2, 1, 0)

        if exact_match:
            return None
        # try matching if exact_match is False
        masked_forward = yield_connection_identifiers(forward)
        masked_reverse = yield_connection_identifiers(reverse)
        for mask_for, mask_rev in zip(masked_forward, masked_reverse):
            if mask_for in self.dihedral_types:
                return self.dihedral_types[mask_for], (0, 1, 2, 3)
            elif mask_rev in self.dihedral_types:
                return self.dihedral_types[mask_rev], (3, 2, 1, 0)
        return None  # return no match

    def _get_improper_type(self, identifier, exact_match=False):
        """Get a particular improper_type between `identifier` from this ForceField."""
        equiv_idx = [(0, i, j, k) for (i, j, k) in itertools.permutations((1, 2, 3), 3)]
        if isinstance(identifier, str):
            forward = identifier
            equivalent = improper_equivalents_string_identifier(identifier)
        else:
            if len(identifier) == 4:  # add wildcard bonds
                identifier.append("~")
                identifier.append("~")
                identifier.append("~")
            elif len(identifier) != 7:
                raise ValueError(
                    f"ImproperType potential can only "
                    f"be extracted for four atoms and three bonds. Provided {len(identifier)}"
                )

            forward = connection_identifier_to_string(identifier)
            equivalent = [
                [
                    identifier[m],
                    identifier[n],
                    identifier[o],
                    identifier[p],
                    identifier[n + 3],
                    identifier[o + 3],
                    identifier[p + 3],
                ]
                for (m, n, o, p) in equiv_idx
            ]

        if forward in self.improper_types:
            return self.improper_types[forward], (0, 1, 2, 3)

        if equivalent:
            for eq, order in zip(equivalent, equiv_idx):
                eq_key = connection_identifier_to_string(eq)
                if eq_key in self.improper_types:
                    return self.improper_types[eq_key], order

        if exact_match:
            return None
        # try matching if exact_match is False
        masked_forward = yield_connection_identifiers(forward)
        if equivalent:
            masked_equivalents = [
                yield_connection_identifiers(equiv) for equiv in equivalent
            ]
            for mask_for in masked_forward:
                if mask_for in self.improper_types:
                    return self.improper_types[mask_for], (0, 1, 2, 3)
                for check_equivalent, order in zip(masked_equivalents, equiv_idx):
                    # iterate through all equivalent impropers as iterators, in sync with forward mask
                    if next(check_equivalent) in self.improper_types:
                        return self.improper_types[check_equivalent], order
        else:  # no zip if no equivalents
            for mask_for in masked_forward:
                if mask_for in self.improper_types:
                    return self.improper_types[mask_for], (0, 1, 2, 3)

        return None  # return no match

    def _get_virtual_type(
        self, atom_types, return_match_order=False, exact_match=False
    ):
        """Get a particular virtual_type between `atom_types` from this ForceField."""

        forward = FF_TOKENS_SEPARATOR.join(atom_types)
        n_elements = len(atom_types)
        match = None
        if forward in self.virtual_types:
            match = self.virtual_types[forward], tuple(range(n_elements))
            return match
        return None

    def __repr__(self):
        """Return a formatted representation of the Forcefield."""
        return (
            f"<ForceField {self.name},\n "
            f"{len(self.atom_types)} AtomTypes,\n "
            f"{len(self.bond_types)} BondTypes,\n "
            f"{len(self.angle_types)} AngleTypes,\n "
            f"{len(self.dihedral_types)} DihedralTypes,\n "
            f"{len(self.improper_types)} ImproperType,\n "
            f"{len(self.pairpotential_types)} PairPotentialType,\n "
            f"{len(self.virtual_types)} VirtualSiteType,\n "
            f"id: {id(self)}>"
        )

    def __str__(self):
        """Return a string representation of the ForceField."""
        return f"<ForceField {self.name}, id: {id(self)}>"

    def __eq__(self, other):
        # TODO: units don't match between gmso and ffutils loading
        return all(
            [
                self.name == other.name,
                self.version == other.version,
                self.atom_types == other.atom_types,
                self.bond_types == other.bond_types,
                self.angle_types == other.angle_types,
                self.dihedral_types == other.dihedral_types,
                self.improper_types == other.improper_types,
                self.pairpotential_types == other.pairpotential_types,
                self.scaling_factors == other.scaling_factors,
                self.combining_rule == other.combining_rule,
                # self.units == other.units,
            ]
        )

    def to_xml(self, filename, overwrite=False):
        """Write this ForceField to a GMSO XML file.

        Parameters
        ----------
        filename: Union[str, pathlib.Path]
            The filename to write the XML file to

        overwrite: bool, default=False
            If True, overwrite an existing file if it exists
        """
        ff_el = etree.Element(
            "ForceField",
            attrib={"name": str(self.name), "version": str(self.version)},
        )

        metadata = etree.SubElement(ff_el, "FFMetaData")
        if self.scaling_factors.get("electrostatics14Scale") is not None:
            metadata.attrib["electrostatics14Scale"] = str(
                self.scaling_factors.get("electrostatics14Scale")
            )
        if self.scaling_factors.get("nonBonded14Scale") is not None:
            metadata.attrib["nonBonded14Scale"] = str(
                self.scaling_factors.get("nonBonded14Scale")
            )
        if self.combining_rule is not None:
            metadata.attrib["combiningRule"] = str(self.combining_rule)

        # ToDo: ParameterUnitsDefintions and DefaultUnits
        if self.units:
            str_unytDict = copy.copy(self.units)
            for key, value in str_unytDict.items():
                str_unytDict[key] = str(value)
            etree.SubElement(metadata, "Units", attrib=str_unytDict)
        else:
            etree.SubElement(
                metadata,
                "Units",
                attrib={
                    "energy": "kJ",
                    "distance": "nm",
                    "mass": "amu",
                    "charge": "elementary_charge",
                },
            )

        at_groups = self.group_atom_types_by_expression()
        for expr, atom_types in at_groups.items():
            atypes = etree.SubElement(ff_el, "AtomTypes", attrib={"expression": expr})
            params_units_def = None
            for atom_type in atom_types:
                if params_units_def is None:
                    params_units_def = {}
                    for param, value in atom_type.parameters.items():
                        params_units_def[param] = value.units
                        etree.SubElement(
                            atypes,
                            "ParametersUnitDef",
                            attrib={
                                "parameter": param,
                                "unit": str(value.units),
                            },
                        )

                atypes.append(atom_type.etree(units=params_units_def))

        bond_types_groups = self.group_bond_types_by_expression()
        angle_types_groups = self.group_angle_types_by_expression()
        dihedral_types_groups = self.group_dihedral_types_by_expression()
        improper_types_groups = self.group_improper_types_by_expression()
        virtual_types_groups = self.group_virtual_types_by_expression()

        for tag, potential_group in [
            ("BondTypes", bond_types_groups),
            ("AngleTypes", angle_types_groups),
            ("DihedralTypes", dihedral_types_groups),
            ("DihedralTypes", improper_types_groups),
        ]:
            for expr, potentials in potential_group.items():
                potential_group = etree.SubElement(
                    ff_el, tag, attrib={"expression": expr}
                )
                params_units_def = None
                for potential in potentials:
                    if params_units_def is None:
                        params_units_def = {}
                        for param, value in potential.parameters.items():
                            params_units_def[param] = value.units
                            etree.SubElement(
                                potential_group,
                                "ParametersUnitDef",
                                attrib={
                                    "parameter": param,
                                    "unit": str(value.units),
                                },
                            )

                    potential_group.append(potential.etree(params_units_def))

        # handle virtual types writing
        tag = "VirtualSiteTypes"
        for expr, virtual_types in virtual_types_groups.items():
            virtualsite_group = etree.SubElement(
                ff_el,
                tag,
            )
            position_group = etree.SubElement(
                virtualsite_group, "Position", attrib={"expression": expr[1]}
            )
            potential_group = etree.SubElement(
                virtualsite_group, "Potential", attrib={"expression": expr[0]}
            )

            params_units_def = None  # stores both potential and position keys
            for virtual_type in virtual_types:
                if params_units_def is None:
                    params_units_def = {}
                    for (
                        param,
                        value,
                    ) in virtual_type.virtual_position.parameters.items():
                        params_units_def[param] = value.units
                        etree.SubElement(
                            position_group,
                            "ParametersUnitDef",
                            attrib={
                                "parameter": param,
                                "unit": str(value.units),
                            },
                        )
                    for (
                        param,
                        value,
                    ) in virtual_type.virtual_potential.parameters.items():
                        params_units_def[param] = value.units
                        etree.SubElement(
                            potential_group,
                            "ParametersUnitDef",
                            attrib={
                                "parameter": param,
                                "unit": str(value.units),
                            },
                        )
                # attach potential to VirtualSitType
                virtualsite_group.append(virtual_type.etree(params_units_def))

        ff_etree = etree.ElementTree(element=ff_el)

        if not isinstance(filename, Path):
            filename = Path(filename)

        if filename.suffix != ".xml":
            from gmso.exceptions import ForceFieldError

            raise ForceFieldError(
                f"The filename {filename!s} is not an XML file. "
                f"Please provide filename with .xml extension"
            )

        if not overwrite and filename.exists():
            raise FileExistsError(
                f"File {filename} already exists. Consider "
                f"using overwrite=True if you want to overwrite "
                f"the existing file."
            )

        ff_etree.write(
            str(filename),
            pretty_print=True,
            xml_declaration=True,
            encoding="utf-8",
        )
