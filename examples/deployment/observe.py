"""Explicitly borrow an existing read-only session. Importing this file does no I/O."""

from alpha_agent_sdk import Rigo


async def check(station_file, evidence_directory):
    report = await Rigo().stations.doctor(station_file, output=evidence_directory)
    if report.status != "OBSERVE_READY" or report.command_rpc_delta != 0:
        raise RuntimeError(report.blockers)
    return report
