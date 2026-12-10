import abc
import functools
import importlib.util
from importlib.resources import files
from pathlib import Path
from typing import ClassVar

from lxml import etree

from gmso.exceptions import ForceFieldParseError
from gmso.forcefield_xml._foyer_schema import ForceField as FoyerForceField
from gmso.forcefield_xml._gmso_schema import ForceField as GMSOForceField
from gmso.utils.ff_utils import _validate_schema as validate_gmso_schema
from gmso.utils.ff_utils import validate

custom_forcefields = {}

FOYER_XML_UNITS = {
    "energy": "kJ",
    "distance": "nm",
    "mass": "amu",
    "charge": "elementary_charge",
}


@functools.cache
def _register_gaff():
    """Register antefoyer's GAFF XML as "gaff" if antefoyer is installed."""
    if "gaff" in custom_forcefields or importlib.util.find_spec("antefoyer") is None:
        return
    custom_forcefields["gaff"] = str(files("antefoyer") / "xml" / "gaff.xml")


def _foyer_forcefield_path(name):
    return Path(str(files("foyer") / "forcefields" / "xml" / f"{name}.xml"))


def load_forcefield_xml(xml_loc, strict=False, greedy=True):
    """Load a Foyer or GMSO forcefield XML file as a gmso.ForceField.

    A file whose root has an ``FFMetaData`` child is read as GMSO XML and
    validated; any other file is read as Foyer XML in kJ, nm, amu and
    elementary charge.

    Parameters
    ----------
    xml_loc : str or pathlib.Path
        Path to a ``.xml`` file, a name registered with
        ``register_custom_forcefield``, or the name of a forcefield bundled
        with Foyer, such as ``"oplsaa"``.
    strict : bool, default=False
        For GMSO XML, also check that every atom type or class used by a
        bonded type is defined in ``AtomTypes``.
    greedy : bool, default=True
        For GMSO XML in strict mode, stop at the first missing atom type.

    Returns
    -------
    gmso.ForceField

    Raises
    ------
    FileNotFoundError
        If ``xml_loc`` is not an existing XML file or a known forcefield name.
    ForceFieldParseError
        If the XML cannot be parsed into a forcefield.
    MissingAtomTypesError
        If ``strict`` is True and a GMSO XML bonded type uses an undefined atom
        type or class.
    """
    _register_gaff()
    path = Path(xml_loc)
    if path.suffix != ".xml":
        name = str(xml_loc)
        if name in custom_forcefields:
            path = Path(custom_forcefields[name])
        elif importlib.util.find_spec("foyer") is not None:
            path = _foyer_forcefield_path(name)
    if not path.is_file():
        raise FileNotFoundError(
            f"{xml_loc} is not an XML file, a registered forcefield name, "
            "or a forcefield bundled with Foyer."
        )

    try:
        ff_etree = etree.parse(path)
    except etree.XMLSyntaxError as e:
        raise ForceFieldParseError(f"{path} is not valid XML: {e}") from e
    root = ff_etree.getroot()
    is_gmso_xml = root.find("FFMetaData") is not None
    if is_gmso_xml:
        validate(ff_etree, strict=strict, greedy=greedy)

    try:
        if is_gmso_xml:
            return GMSOForceField.load_from_etree(root).to_gmso_ff()
        ff = FoyerForceField.load_from_etree(root).to_gmso_ff()
    except (IndexError, KeyError, ValueError) as e:
        raise ForceFieldParseError(
            f"Could not read {path} as a forcefield: {e!r}"
        ) from e
    ff.units = dict(FOYER_XML_UNITS)
    return ff


class XMLLoader:
    """Object to provide methods to forcefields shipped with Foyer/GMSO.

    Attributes
    __________
    loaded_ffs : dict, keys are strings, values are the loaded forcefield
        This is a place to store loaded xmls, which can be accessed through
        the getter by indexing the object. xmls are only stored once,
        and custom_xml is where a forcefield is stored from path. Note: This is a
        class level attribute.

    Methods
    _______
    get_ff(ffname="oplsaa"):
        Load and directly return the forcefield xml from Foyer/GMSO or a path.
        Parameters
        __________
        ffname : str
            Name of forcefield to load or path to load

    load(ffname="oplsaa"):
        Load and return the forcefield xml from Foyer/GMSO or a path.

    Notes
    -----
    This class caches it caches the loaded forcefield files. A method called
    `clear_loaded_ffs` can be used to clear the cache.
    """

    loaded_ffs = None
    overwritten_custom_ffs = None
    search_foyer = False

    @abc.abstractmethod
    def load_xml(self, xml_path) -> FoyerForceField | GMSOForceField:
        """Load the xml file"""
        return NotImplemented

    @classmethod
    def get_ff(cls, ffname: str | Path) -> FoyerForceField | GMSOForceField:
        """Load and directly return the forcefield xml from Foyer or a path.
        Parameters
        __________
        ffname : str, pathlib.Path
            Name of forcefield to load or path of the foyer XML file

        Returns
        _______
        ff : the parsed Foyer or GMSO forcefield XML model
        """
        loader = cls()
        return loader.load(ffname)

    def load(self, ffname) -> FoyerForceField | GMSOForceField:
        """Load and return the forcefield xml from Foyer or a path.
        Parameters
        __________
        ffname : str, pathlib.Path
              Name of forcefield to load or path of the foyer XML file. This is how the loaded forcefield can be accessed.

        Returns
        ______
        ff : the parsed Foyer or GMSO forcefield XML model

        Notes
        -----
        This method returns a parsed foyer XML by either taking the path of the foyer XML or If ffname is a string that doesn't end in `.xml`,
        it will check the `custom_forcefields` global dictionary for the path and if not found
        check the foyer/forcefields/xml directory for a file named `ffname`+'.xml' and try to
        load it from there.

        Accessing a local forcefields xmls/tip3p.xml:
        ```python
        from gmso.forcefield_xml import FoyerFFs
        loader = FoyerFFs()
        loader.load("xmls/tip3p.xml")
        loader["tip3p"] #Access method 1
        loader.tip3p #Access method 2
        ```

        Warnings
        --------
        This method caches the loaded forcefields by name, please use the clear_cache method
        if you changed the forcefield XML file. This might be especially relavent when using from a jupyter notebook.
        """
        _register_gaff()
        if ffname in self.loaded_ffs and ffname not in self.overwritten_custom_ffs:
            return self.loaded_ffs[ffname]

        ff_path = Path(ffname)

        if ffname in custom_forcefields:
            self.loaded_ffs[ffname] = self.load_xml(xml_path=custom_forcefields[ffname])
            self.overwritten_custom_ffs.discard(ffname)
            return self.loaded_ffs[ffname]

        if self._is_xml(ff_path):
            self.loaded_ffs[ff_path.stem] = self.load_xml(xml_path=ff_path.resolve())
        elif self.search_foyer:
            self.loaded_ffs[ff_path.stem] = self.load_xml(
                _foyer_forcefield_path(ffname)
            )
        else:
            raise FileNotFoundError(
                f"{ffname} not found, it isn't registered forcefiled name or a XML file."
            )

        return self.loaded_ffs[ff_path.stem]

    def __getitem__(self, ffname) -> FoyerForceField | GMSOForceField:
        """Get function for indexing by loaded forcefields."""
        return self.loaded_ffs[ffname]

    def __getattr__(self, item) -> FoyerForceField | GMSOForceField:
        """Accessor for loaded forcefields."""
        if item in self.loaded_ffs:
            return self.loaded_ffs[item]
        else:
            raise AttributeError(f"{self.__class__.__name__} has no attribute {item}")

    def register_custom_forcefield(
        self, name: str, path_: str | Path, overwrite: bool = True
    ) -> None:
        """Register a custom foyer/gmso forcefield's XML path to load.

        Parameters
        ----------
        name: str
            The unique name of the custom forcefield
        path_: str, Path
            The XML path for the forcefield XML file
        """
        if not overwrite and name in custom_forcefields:
            raise ValueError(
                f"Forcefield {name} is already registered to point to "
                f"{custom_forcefields[name]}. Please use overwrite=True "
                f"if you wish to overwrite it."
            )
        if overwrite and name in custom_forcefields:
            self.overwritten_custom_ffs.add(name)

        custom_forcefields[name] = str(path_)

    def clear_cache(self):
        self.loaded_ffs = {}
        self.overwritten_custom_ffs = set()

    @staticmethod
    def _is_xml(path_: Path) -> bool:
        return path_.suffix == ".xml"


class FoyerFFs(XMLLoader):
    """Utility class to load foyer forcefields."""

    loaded_ffs: ClassVar[dict] = {}
    overwritten_custom_ffs: ClassVar[set] = set()
    search_foyer = True

    def load_xml(self, xml_path):
        """Return the foyer Forcefield object from the relative path ``xml_path`` inside the foyer package."""
        with open(xml_path) as ff_file:
            root = etree.parse(ff_file).getroot()
            return FoyerForceField.load_from_etree(root)


class GMSOFFs(XMLLoader):
    """Utility class to load gmso forcefields."""

    loaded_ffs: ClassVar[dict] = {}
    overwritten_custom_ffs: ClassVar[set] = set()
    search_foyer = False

    def load_xml(self, xml_path):
        """Return the gmso Forcefield object from the relative path ``xml_path`` for a gmso XML."""
        with open(xml_path) as ff_file:
            ff_etree = etree.parse(ff_file)
            validate_gmso_schema(ff_etree)
            root = ff_etree.getroot()
            return GMSOForceField.load_from_etree(root)
