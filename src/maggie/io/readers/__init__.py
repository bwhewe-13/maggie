"""Format readers. Importing this package registers every reader.

To add a format, write a :class:`maggie.io.base.Reader` subclass decorated
with :func:`maggie.io.base.register` in a module here and import it below.
"""

from maggie.io.readers import arrays, ndiffusion  # noqa: F401
