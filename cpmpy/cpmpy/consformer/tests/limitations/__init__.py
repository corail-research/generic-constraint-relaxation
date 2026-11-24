"""Tests of the known limitations of the method (see LIMITATIONS.md): they check the correct behaviour, so they FAIL until
the limitation is fixed, and are kept here for that future fix. They run with the rest of the suite (consformer/test.py),
unless the --skip-limitations flag is given:
    python cpmpy/consformer/test.py --skip-limitations
When a limitation is fixed, move its test back to the module of tests/ it belongs to.
Every test*.py module of this folder is picked up automatically by test.load_tests."""
