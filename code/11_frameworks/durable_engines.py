"""The refund flow from langgraph_durable.py on two durable-execution engines: DBOS and Temporal.

Flow: plan -> search x3 -> call_refund_api (retries) -> wait for approval -> finish. Each engine gets the same test:
a process dies (os._exit) inside call_refund_api, a new one takes over, and executions.log shows what ran again.

DBOS: a library. Workflows and steps are decorated Python functions; each step's result is written to a database
      (SQLite here, Postgres in production). On DBOS.launch() a new process re-runs pending workflows from the top,
      and every step that already has a recorded result returns it without running.
Temporal: a server plus workers. The server stores each workflow's event history; workers run workflow code
      (which must be deterministic) and activities (the side effects). When a worker dies, the server times out
      the activity and retries it, and a new worker rebuilds the workflow's state by replaying the history.
Run: python durable_engines.py [dbos|temporal]      Needs: pip install dbos temporalio
The first Temporal run downloads the Temporal dev server (the `temporal` CLI binary) into the temp directory.
"""
import asyncio
import logging
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

from dbos import DBOS, SetWorkflowID
from temporalio import activity, workflow
from temporalio.client import Client
from temporalio.common import RetryPolicy
from temporalio.worker import UnsandboxedWorkflowRunner, Worker

WORK = os.environ.get("WORK_DIR", tempfile.gettempdir())
LOG = os.path.join(WORK, "executions.log")
WF_ID = "refund-A1001"


def log(event: str) -> None:
    with open(LOG, "a") as f:
        f.write(event + "\n")


def executions(start: int = 0) -> str:
    return ", ".join(open(LOG).read().splitlines()[start:])


def fresh_log() -> None:
    if os.path.exists(LOG):
        os.remove(LOG)


# ---- DBOS ------------------------------------------------------------------------------------------------------
@DBOS.step()
def plan() -> list[str]:
    log("plan")
    return ["orders", "payments", "tickets"]


@DBOS.step()
def search(order_id: str, source: str) -> str:
    log(f"search:{source}")
    return f"{source}: record for {order_id}"


@DBOS.step(retries_allowed=True, max_attempts=3, interval_seconds=0.01, backoff_rate=1.0)
def call_refund_api(order_id: str) -> str:
    attempts = sum(1 for line in open(LOG) if line.startswith("call_refund_api")) + 1
    log(f"call_refund_api attempt {attempts}")
    if os.environ.get("CRASH") == "1":
        os._exit(1)                                  # the process dies: no exception handler, no cleanup
    if attempts <= 3:                                # attempt 1 was the crash; 2 and 3 fail; 4 succeeds
        raise ConnectionError("refund API timed out")
    return "rf_7781"


@DBOS.step()
def finish(decision: str) -> str:
    log("finish")
    return "refund issued" if decision == "approve" else "refund cancelled"


@DBOS.workflow()
def refund(order_id: str) -> str:
    log("workflow body")                             # not a step: runs again on every recovery and fork
    evidence = [search(order_id, source) for source in plan()]
    refund_id = call_refund_api(order_id)
    decision = DBOS.recv("approval", timeout_seconds=60)        # durable wait for a message; None on timeout
    log(f"approve:{decision}")
    return finish(decision)


def dbos_start() -> None:
    DBOS(config={"name": "refunds", "system_database_url": f"sqlite:///{os.path.join(WORK, 'dbos.sqlite')}",
                 "console_log_level": "CRITICAL"})
    DBOS.launch()                                    # also recovers this executor's PENDING workflows


def run_dbos() -> None:
    fresh_log()
    db = os.path.join(WORK, "dbos.sqlite")
    if os.path.exists(db):
        os.remove(db)
    child = subprocess.run([sys.executable, __file__, "--dbos-child"], env={**os.environ, "CRASH": "1"})
    print("DBOS (a library; state in a SQLite file)")
    print(f"1. child process exited with code {child.returncode} inside call_refund_api")
    print("   executions so far:", executions())
    seen = len(open(LOG).read().splitlines())

    dbos_start()                                     # a new process would do exactly this
    DBOS.send(WF_ID, "approve", topic="approval")    # stored in the database until the workflow's recv reads it
    result = DBOS.retrieve_workflow(WF_ID).get_result()
    print("2. DBOS.launch() recovered the workflow. Executions after recovery:", executions(seen))
    print(f"3. sent 'approve' -> {result}. Recorded steps:",
          ", ".join(f"{s['function_id']} {s['function_name']}" for s in DBOS.list_workflow_steps(WF_ID)))

    seen = len(open(LOG).read().splitlines())
    recv_step = next(s["function_id"] for s in DBOS.list_workflow_steps(WF_ID) if s["function_name"] == "DBOS.recv")
    fork = DBOS.fork_workflow(WF_ID, recv_step)      # a new workflow: steps before recv_step are copied, not re-run
    DBOS.send(fork.workflow_id, "reject", topic="approval")
    print(f"4. fork_workflow from step {recv_step} (DBOS.recv), sent 'reject' -> {fork.get_result()}")
    print("   executions in the fork:", executions(seen))
    log_lines = open(LOG).read().splitlines()
    print(f"   in total: 'workflow body' ran {log_lines.count('workflow body')} times, 'plan' "
          f"{log_lines.count('plan')} time, 'finish' {log_lines.count('finish')} times")
    DBOS.destroy()


# ---- Temporal --------------------------------------------------------------------------------------------------
@activity.defn(name="plan")
def t_plan() -> list[str]:
    log("plan")
    return ["orders", "payments", "tickets"]


@activity.defn(name="search")
def t_search(order_id: str, source: str) -> str:
    log(f"search:{source}")
    return f"{source}: record for {order_id}"


@activity.defn(name="call_refund_api")
def t_call_refund_api(order_id: str) -> str:
    attempt = activity.info().attempt                # counted by the server, so it survives the crash
    log(f"call_refund_api attempt {attempt}")
    if os.environ.get("CRASH") == "1":
        os._exit(1)
    if attempt <= 3:
        raise ConnectionError("refund API timed out")
    return "rf_7781"


@activity.defn(name="finish")
def t_finish(decision: str) -> str:
    log("finish")
    return "refund issued" if decision == "approve" else "refund cancelled"


@workflow.defn
class Refund:
    def __init__(self) -> None:
        self.decision: str | None = None

    @workflow.signal
    def approve(self, decision: str) -> None:
        self.decision = decision

    @workflow.run
    async def run(self, order_id: str) -> str:
        log(f"workflow body (replaying={workflow.unsafe.is_replaying()})")
        timeout = {"start_to_close_timeout": timedelta(seconds=2)}     # how soon the server notices a dead worker
        sources = await workflow.execute_activity(t_plan, **timeout)
        evidence = await asyncio.gather(*[workflow.execute_activity(t_search, args=[order_id, s], **timeout)
                                          for s in sources])
        refund_id = await workflow.execute_activity(
            t_call_refund_api, order_id, **timeout,
            retry_policy=RetryPolicy(maximum_attempts=4, initial_interval=timedelta(milliseconds=10),
                                     backoff_coefficient=1.0))
        await workflow.wait_condition(lambda: self.decision is not None)    # durable wait for a signal
        log(f"approve:{self.decision}")
        return await workflow.execute_activity(t_finish, self.decision, **timeout)


def temporal_worker(client: Client) -> Worker:
    # Unsandboxed only so the workflow body can write to the demo log; keep the sandbox in real code.
    # A short sticky timeout: the server stops waiting for the dead worker after 1 s instead of 5 s.
    return Worker(client, task_queue="refunds", workflows=[Refund],
                  activities=[t_plan, t_search, t_call_refund_api, t_finish],
                  activity_executor=ThreadPoolExecutor(4), workflow_runner=UnsandboxedWorkflowRunner(),
                  sticky_queue_schedule_to_start_timeout=timedelta(seconds=1))


async def temporal_child(address: str) -> None:
    async with temporal_worker(await Client.connect(address)):
        await asyncio.sleep(60)                      # dies in call_refund_api long before this


async def run_temporal() -> None:
    from temporalio.testing import WorkflowEnvironment
    fresh_log()
    stdout = os.dup(1)
    os.dup2(os.open(os.devnull, os.O_WRONLY), 1)     # hide the dev server's startup banner
    try:
        env = await WorkflowEnvironment.start_local(dev_server_log_level="error")
    finally:
        os.dup2(stdout, 1)
    async with env:
        address = env.client.service_client.config.target_host
        handle = await env.client.start_workflow(Refund.run, "A1001", id=WF_ID, task_queue="refunds")
        child = subprocess.run([sys.executable, __file__, "--temporal-child", address],
                               env={**os.environ, "CRASH": "1"})
        print("Temporal (a server that stores the event history, plus worker processes)")
        print(f"1. worker process exited with code {child.returncode} inside call_refund_api")
        print("   executions so far:", executions())
        seen = len(open(LOG).read().splitlines())

        async with temporal_worker(env.client):      # a new worker on the same task queue
            await handle.signal(Refund.approve, "approve")
            result = await handle.result()
        print("2. a new worker took over. Executions after the crash:", executions(seen))
        print("3. signal 'approve' ->", result)
        events = (await handle.fetch_history()).events
        print(f"   the server's history for this workflow has {len(events)} events")


if __name__ == "__main__":
    logging.getLogger("temporalio").setLevel(logging.CRITICAL)        # hide the expected retry tracebacks
    if sys.argv[1:2] == ["--dbos-child"]:
        dbos_start()
        with SetWorkflowID(WF_ID):
            refund("A1001")
    elif sys.argv[1:2] == ["--temporal-child"]:
        asyncio.run(temporal_child(sys.argv[2]))
    else:
        engines = sys.argv[1:] or ["dbos", "temporal"]
        if "dbos" in engines:
            run_dbos()
        if "temporal" in engines:
            if "dbos" in engines:
                print()
            asyncio.run(run_temporal())
