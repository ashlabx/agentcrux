"""The old name of agentcrux.workflows. It will be removed."""

import warnings

from .workflows import *  # noqa: F403

warnings.warn("agentcrux.dbos is now called agentcrux.workflows", DeprecationWarning, stacklevel=2)
