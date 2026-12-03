"""magic_state_supply.py — Simple magic-state factory supply generator.

Produces explicit supply tokens and supply-by-cycle profiles in EC-cycle units.
This module is independent of the circuit compiler and contains no PPR logic.
Supply tokens are the unit of work consumed by future schedulers (greedy, CP-SAT).

Usage::

    from magic_state_supply import SimpleMagicFactoryConfig, generate_simple_magic_supply

    config = SimpleMagicFactoryConfig(
        num_factories=2,
        period_cycles=10,
        batch_size=1,
        horizon_cycles=40,
    )
    profile = generate_simple_magic_supply(config)
    print_magic_supply_summary(profile)

Supply formula (per cycle t, after factory_latency)::

    supply(t) = num_factories * batch_size   if (t - factory_latency) % period_cycles == 0
    supply(t) = 0                            otherwise

Future schedulers consume MagicSupplyProfile.tokens and enforce::

    start_cycle[demand_i] >= token.ready_cycle   for the assigned token
"""
from __future__ import annotations

from dataclasses import dataclass, field

import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class SimpleMagicFactoryConfig:
    """Configuration for a fleet of identical magic-state factories.

    Parameters
    ----------
    num_factories    : Number of identical factories running in parallel.
    period_cycles    : EC cycles between successive batches from one factory.
    batch_size       : Magic states produced per factory per period.
    buffer_capacity  : Max storable magic states at once (None = unlimited).
                       Stored for future scheduler use; not enforced here.
    horizon_cycles   : Generate tokens up to and including this EC cycle.
    factory_latency  : Delay before first production (cycles from 0).
    initial_inventory: Pre-loaded magic states available at cycle 0.
    magic_state_type : Label for the produced state type (e.g. "T_MAGIC").
    shared_buffer    : Whether all factories share a single buffer pool.
    verbose          : Print a summary immediately after generation.
    """
    num_factories: int = 1
    period_cycles: int = 10
    batch_size: int = 1
    buffer_capacity: int | None = None

    horizon_cycles: int = 100
    factory_latency: int = 0
    initial_inventory: int = 0
    magic_state_type: str = "T_MAGIC"

    shared_buffer: bool = True
    verbose: bool = False


# ---------------------------------------------------------------------------
# Token
# ---------------------------------------------------------------------------

@dataclass
class MagicSupplyToken:
    """One produced magic state, available for consumption at ready_cycle.

    Future schedulers assign one token per non-Clifford PPR demand and enforce::

        demand.start_cycle >= token.ready_cycle

    Fields
    ------
    token_id             : Stable, readable unique identifier.
    ready_cycle          : Earliest EC cycle this token can be consumed.
    factory_id           : Producing factory (0-based); -1 for initial inventory.
    magic_state_type     : Type label matching the factory config.
    batch_index          : Production batch index (0-based); -1 for inventory.
    token_index_in_batch : Position within the batch (0-based).
    metadata             : Arbitrary key-value annotations.
    """
    token_id: str
    ready_cycle: int
    factory_id: int
    magic_state_type: str
    batch_index: int
    token_index_in_batch: int
    metadata: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Profile
# ---------------------------------------------------------------------------

@dataclass
class MagicSupplyProfile:
    """Complete magic-state supply profile over [0, horizon_cycles].

    Fields
    ------
    config                     : Config used to generate this profile.
    tokens                     : All tokens (inventory + factory), sorted by
                                 ready_cycle.  Scheduler input.
    supply_by_cycle            : {cycle: tokens_produced_at_that_cycle}.
                                 Sparse — only production cycles are keys.
    cumulative_supply_by_cycle : {cycle: cumulative_tokens_up_to_that_cycle}.
                                 Sparse — same key set as supply_by_cycle.
    initial_inventory_tokens   : Subset of tokens from initial_inventory.
    metrics                    : Summary statistics.
    logs                       : Informational messages (e.g. buffer note).
    """
    config: SimpleMagicFactoryConfig
    tokens: list[MagicSupplyToken]
    supply_by_cycle: dict[int, int]
    cumulative_supply_by_cycle: dict[int, int]
    initial_inventory_tokens: list[MagicSupplyToken]
    metrics: dict
    logs: list[str]


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

class MagicSupplyConfigError(ValueError):
    """Raised for invalid SimpleMagicFactoryConfig field values."""


def _validate_config(cfg: SimpleMagicFactoryConfig) -> None:
    if cfg.num_factories <= 0:
        raise MagicSupplyConfigError(
            f"num_factories must be > 0, got {cfg.num_factories}"
        )
    if cfg.period_cycles <= 0:
        raise MagicSupplyConfigError(
            f"period_cycles must be > 0, got {cfg.period_cycles}"
        )
    if cfg.batch_size <= 0:
        raise MagicSupplyConfigError(
            f"batch_size must be > 0, got {cfg.batch_size}"
        )
    if cfg.horizon_cycles < 0:
        raise MagicSupplyConfigError(
            f"horizon_cycles must be >= 0, got {cfg.horizon_cycles}"
        )
    if cfg.factory_latency < 0:
        raise MagicSupplyConfigError(
            f"factory_latency must be >= 0, got {cfg.factory_latency}"
        )
    if cfg.initial_inventory < 0:
        raise MagicSupplyConfigError(
            f"initial_inventory must be >= 0, got {cfg.initial_inventory}"
        )
    if cfg.buffer_capacity is not None and cfg.buffer_capacity < 0:
        raise MagicSupplyConfigError(
            f"buffer_capacity must be None or >= 0, got {cfg.buffer_capacity}"
        )


# ---------------------------------------------------------------------------
# Main public API
# ---------------------------------------------------------------------------

def generate_simple_magic_supply(
    config: SimpleMagicFactoryConfig,
) -> MagicSupplyProfile:
    """Generate a magic-state supply profile from a factory config.

    Steps
    -----
    1. Validate config.
    2. Create initial_inventory tokens (ready_cycle = 0).
    3. For each factory f, produce batch_size tokens at every cycle
       factory_latency + k * period_cycles  (k = 0, 1, 2, ...)
       up to horizon_cycles.
    4. Build supply_by_cycle and cumulative_supply_by_cycle.
    5. Return MagicSupplyProfile.

    Parameters
    ----------
    config : SimpleMagicFactoryConfig

    Returns
    -------
    MagicSupplyProfile
    """
    _validate_config(config)

    logs: list[str] = []
    supply_by_cycle: dict[int, int] = {}
    initial_inventory_tokens: list[MagicSupplyToken] = []
    factory_tokens: list[MagicSupplyToken] = []

    # -- Step 1: initial inventory (ready_cycle = 0) -----------------------
    for i in range(config.initial_inventory):
        tok = MagicSupplyToken(
            token_id=f"init_token_{i}",
            ready_cycle=0,
            factory_id=-1,
            magic_state_type=config.magic_state_type,
            batch_index=-1,
            token_index_in_batch=i,
            metadata={"source": "initial_inventory"},
        )
        initial_inventory_tokens.append(tok)
        supply_by_cycle[0] = supply_by_cycle.get(0, 0) + 1

    # -- Step 2: factory production ----------------------------------------
    for f in range(config.num_factories):
        batch_idx = 0
        cycle = config.factory_latency
        while cycle <= config.horizon_cycles:
            for t in range(config.batch_size):
                tok = MagicSupplyToken(
                    token_id=f"factory_{f}_batch_{batch_idx}_token_{t}",
                    ready_cycle=cycle,
                    factory_id=f,
                    magic_state_type=config.magic_state_type,
                    batch_index=batch_idx,
                    token_index_in_batch=t,
                    metadata={},
                )
                factory_tokens.append(tok)
                supply_by_cycle[cycle] = supply_by_cycle.get(cycle, 0) + 1
            batch_idx += 1
            cycle += config.period_cycles

    # -- Step 3: merge and sort all tokens ---------------------------------
    all_tokens = initial_inventory_tokens + factory_tokens
    all_tokens.sort(
        key=lambda tok: (
            tok.ready_cycle,
            tok.factory_id,
            tok.batch_index,
            tok.token_index_in_batch,
        )
    )

    # -- Step 4: cumulative supply (sparse — only at production cycles) ----
    cumulative_supply_by_cycle: dict[int, int] = {}
    running = 0
    for cycle in sorted(supply_by_cycle):
        running += supply_by_cycle[cycle]
        cumulative_supply_by_cycle[cycle] = running

    # -- Step 5: metrics ---------------------------------------------------
    total_tokens = len(all_tokens)
    max_supply = max(supply_by_cycle.values(), default=0)
    first_ready = min(supply_by_cycle, default=0)
    last_ready = max(supply_by_cycle, default=0)

    metrics: dict = {
        "num_factories": config.num_factories,
        "period_cycles": config.period_cycles,
        "batch_size": config.batch_size,
        "buffer_capacity": config.buffer_capacity,
        "horizon_cycles": config.horizon_cycles,
        "factory_latency": config.factory_latency,
        "initial_inventory": config.initial_inventory,
        "total_tokens": total_tokens,
        "production_tokens": len(factory_tokens),
        "initial_inventory_count": config.initial_inventory,
        "max_supply_per_cycle": max_supply,
        "first_ready_cycle": first_ready,
        "last_ready_cycle": last_ready,
        "max_possible_inventory_no_consumption": total_tokens,
    }

    logs.append(
        "Buffer capacity is stored for future scheduler use; "
        "this supply module does not consume tokens or enforce buffer dynamics."
    )
    if (
        config.buffer_capacity is not None
        and total_tokens > config.buffer_capacity
    ):
        logs.append(
            f"Note: total tokens ({total_tokens}) exceeds buffer_capacity "
            f"({config.buffer_capacity}). Future CP-SAT scheduler will enforce "
            f"0 <= buffer(t) <= buffer_capacity."
        )

    profile = MagicSupplyProfile(
        config=config,
        tokens=all_tokens,
        supply_by_cycle=supply_by_cycle,
        cumulative_supply_by_cycle=cumulative_supply_by_cycle,
        initial_inventory_tokens=initial_inventory_tokens,
        metrics=metrics,
        logs=logs,
    )

    if config.verbose:
        print_magic_supply_summary(profile)

    return profile


# ---------------------------------------------------------------------------
# Helper: DataFrames / list-of-dicts
# ---------------------------------------------------------------------------

def supply_profile_to_dataframe(profile: MagicSupplyProfile):
    """Return token list as a pandas DataFrame (or list of dicts if no pandas).

    Columns: token_id, ready_cycle, factory_id, magic_state_type,
             batch_index, token_index_in_batch
    """
    rows = [
        {
            "token_id": tok.token_id,
            "ready_cycle": tok.ready_cycle,
            "factory_id": tok.factory_id,
            "magic_state_type": tok.magic_state_type,
            "batch_index": tok.batch_index,
            "token_index_in_batch": tok.token_index_in_batch,
        }
        for tok in profile.tokens
    ]
    try:
        import pandas as pd
        return pd.DataFrame(rows)
    except ImportError:
        return rows


def supply_by_cycle_to_dataframe(profile: MagicSupplyProfile):
    """Return supply-by-cycle as a pandas DataFrame (or list of dicts).

    Columns: ec_cycle, supply, cumulative_supply
    """
    rows = [
        {
            "ec_cycle": c,
            "supply": profile.supply_by_cycle[c],
            "cumulative_supply": profile.cumulative_supply_by_cycle[c],
        }
        for c in sorted(profile.supply_by_cycle)
    ]
    try:
        import pandas as pd
        return pd.DataFrame(rows)
    except ImportError:
        return rows


# ---------------------------------------------------------------------------
# Helper: print summary
# ---------------------------------------------------------------------------

def print_magic_supply_summary(profile: MagicSupplyProfile) -> None:
    """Print a human-readable summary of the supply profile."""
    m = profile.metrics
    w = 38
    print("Magic-State Supply Summary")
    print("-" * 50)
    print(f"  {'num_factories':<{w}} {m['num_factories']}")
    print(f"  {'period_cycles':<{w}} {m['period_cycles']}")
    print(f"  {'batch_size':<{w}} {m['batch_size']}")
    print(f"  {'buffer_capacity':<{w}} {m['buffer_capacity']}")
    print(f"  {'horizon_cycles':<{w}} {m['horizon_cycles']}")
    print(f"  {'factory_latency':<{w}} {m['factory_latency']}")
    print(f"  {'initial_inventory':<{w}} {m['initial_inventory']}")
    print(f"  {'total_tokens':<{w}} {m['total_tokens']}")
    print(f"  {'production_tokens':<{w}} {m['production_tokens']}")
    print(f"  {'max_supply_per_cycle':<{w}} {m['max_supply_per_cycle']}")
    print(f"  {'first_ready_cycle':<{w}} {m['first_ready_cycle']}")
    print(f"  {'last_ready_cycle':<{w}} {m['last_ready_cycle']}")
    if profile.logs:
        print()
        for log in profile.logs:
            print(f"  [note] {log}")


# ---------------------------------------------------------------------------
# Helper: plot
# ---------------------------------------------------------------------------

def plot_magic_supply_profile(
    profile: MagicSupplyProfile,
    path: str | None = None,
) -> None:
    """Plot magic-state supply and cumulative supply vs EC cycle.

    Parameters
    ----------
    profile : MagicSupplyProfile
    path    : Save figure to this path (PNG) if given; otherwise show interactively.
    """
    cfg = profile.config
    cycles = sorted(profile.supply_by_cycle)
    supply = [profile.supply_by_cycle[c] for c in cycles]
    cumulative = [profile.cumulative_supply_by_cycle[c] for c in cycles]

    bar_width = max(1.0, cfg.period_cycles * 0.35)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6), sharex=True)

    ax1.bar(
        cycles, supply,
        width=bar_width,
        color="#4C78A8", edgecolor="#2a4a6e",
        label="Supply per cycle",
    )
    ax1.set_ylabel("Magic states produced")
    ax1.set_title(
        f"Magic-State Supply Profile — "
        f"F={cfg.num_factories}, period={cfg.period_cycles} cycles, "
        f"batch={cfg.batch_size}, horizon={cfg.horizon_cycles}"
    )
    ax1.legend(loc="upper right")
    if supply:
        ax1.set_yticks(range(0, max(supply) + 2))

    ax2.step(cycles, cumulative, where="post", color="#54A24B", linewidth=2,
             label="Cumulative supply")
    ax2.fill_between(cycles, cumulative, step="post", alpha=0.15, color="#54A24B")
    ax2.set_xlabel("EC cycle")
    ax2.set_ylabel("Cumulative magic states")
    ax2.legend(loc="upper left")

    fig.tight_layout()
    if path:
        fig.savefig(path, bbox_inches="tight", dpi=130)
    else:
        plt.show()
    plt.close(fig)
