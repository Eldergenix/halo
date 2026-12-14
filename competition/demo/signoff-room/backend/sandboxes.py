"""Where the harness's bash tool runs: a Baseten sandbox per session, or a local working directory for development.

A sandbox runs one shell command at a time and reads and writes files, which is all the Freehand loop needs: the
model's commands and the transcript file it may edit both live there.
"""

import asyncio
import datetime as dt
import os
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from baseten.sandbox import AsyncSandboxClient, SandboxExpirationPolicyIdle, SandboxLifecycle

# Output past this many characters per stream is cut, so one noisy command cannot flood the context.
OUTPUT_CHARS = 16_000
# A sandbox nobody touches for this long is deleted by Baseten, so an abandoned session stops billing.
SANDBOX_IDLE = dt.timedelta(minutes=20)
WORKDIR = "/workspace"


@dataclass
class CommandResult:
    exit_code: int | None
    stdout: str
    stderr: str
    timed_out: bool = False

    def format_for_model(self) -> str:
        parts = [f"exit {self.exit_code}" if not self.timed_out else "timed out"]
        if self.stdout:
            parts.append(_cut(self.stdout))
        if self.stderr:
            parts.append(f"[stderr]\n{_cut(self.stderr)}")
        return "\n".join(parts)


def _cut(text: str) -> str:
    return (
        text if len(text) <= OUTPUT_CHARS else f"{text[:OUTPUT_CHARS]}\n… cut, {len(text) - OUTPUT_CHARS} more chars"
    )


class Sandbox(Protocol):
    workdir: str

    async def run(self, command: str, timeout_s: float) -> CommandResult: ...
    async def read(self, path: str) -> str: ...
    async def write(self, path: str, content: str) -> None: ...
    async def close(self) -> None: ...


class BasetenSandbox:
    """One Baseten sandbox, created on first use with ``BASETEN_API_KEY`` and deleted on close."""

    workdir = WORKDIR

    def __init__(self, client: AsyncSandboxClient, sandbox) -> None:
        self._client = client
        self._sandbox = sandbox

    @classmethod
    async def create(cls, image: str | None = None) -> "BasetenSandbox":
        client = AsyncSandboxClient(api_key=os.environ["BASETEN_API_KEY"])
        result = await client.create(
            name=f"signoff-harness-{uuid.uuid4().hex[:10]}",
            image=image,
            labels={"app": "signoff-room"},
            lifecycle=SandboxLifecycle(expiration_policies=[SandboxExpirationPolicyIdle(after=SANDBOX_IDLE)]),
        )
        sandbox = cls(client, result)
        await sandbox.run(f"mkdir -p {WORKDIR}", 30)
        return sandbox

    async def run(self, command: str, timeout_s: float) -> CommandResult:
        info = await self._sandbox.process.exec(
            command=command,
            working_dir=WORKDIR,
            timeout=dt.timedelta(seconds=timeout_s),
            wait_for_completion=True,
        )
        status = str(getattr(info.status, "value", info.status))
        return CommandResult(info.exit_code, info.stdout or "", info.stderr or "", timed_out=status == "killed")

    async def read(self, path: str) -> str:
        return await self._sandbox.fs.read(path=path)

    async def write(self, path: str, content: str) -> None:
        await self._sandbox.fs.write(path=path, content=content)

    async def close(self) -> None:
        try:
            await self._client.delete(name=self._sandbox.name)
        finally:
            await self._client.close()


class LocalSandbox:
    """A temporary directory on the API host. No isolation: for development and tests only."""

    def __init__(self) -> None:
        self._dir = tempfile.TemporaryDirectory(prefix="signoff-harness-")
        self.workdir = self._dir.name

    async def run(self, command: str, timeout_s: float) -> CommandResult:
        proc = await asyncio.create_subprocess_shell(
            command, cwd=self.workdir, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
        )
        try:
            out, err = await asyncio.wait_for(proc.communicate(), timeout_s)
        except TimeoutError:
            proc.kill()
            out, err = await proc.communicate()
            return CommandResult(None, out.decode(errors="replace"), err.decode(errors="replace"), timed_out=True)
        return CommandResult(proc.returncode, out.decode(errors="replace"), err.decode(errors="replace"))

    async def read(self, path: str) -> str:
        return Path(path).read_text()

    async def write(self, path: str, content: str) -> None:
        Path(path).write_text(content)

    async def close(self) -> None:
        self._dir.cleanup()
