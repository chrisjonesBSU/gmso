Forcefield XML Loading
======================

The ``gmso.forcefield_xml`` module loads Foyer and GMSO forcefield XML files and converts
them to :class:`~gmso.ForceField` objects. ``gmso.ForceField(path)`` uses these loaders
internally; use them directly to load a forcefield bundled with Foyer by name or to
register a custom forcefield XML.

.. code-block:: python

    from gmso.forcefield_xml import FoyerFFs, GMSOFFs

    oplsaa = FoyerFFs.get_ff("oplsaa").to_gmso_ff()
    custom = GMSOFFs().load("path/to/forcefield.xml").to_gmso_ff()

.. contents:: Contents
   :local:
   :depth: 2

load_forcefield_xml
-------------------

.. autofunction:: gmso.forcefield_xml.load_forcefield_xml

FoyerFFs
--------

.. autoclass:: gmso.forcefield_xml.FoyerFFs
   :members:
   :inherited-members:

GMSOFFs
-------

.. autoclass:: gmso.forcefield_xml.GMSOFFs
   :members:
   :inherited-members:
