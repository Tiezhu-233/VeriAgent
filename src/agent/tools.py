import json

from pydantic import ValidationError

from src.data.records import ClaimInput
from src.retrieval.service import RetrievalService, attempt
from src.utils.config_loader import load_settings

from .budget import Stop
from .contracts import TOOLS, Action, ToolResult
from .policy import allowed_actions
from .query_engine import plan_queries
from .state import RunState


def format_tools_for_prompt():
    return json.dumps(TOOLS, ensure_ascii=False)


class ToolExecutor:
    def __init__(
        self,
        search_config=None,
        fetch_config=None,
        max_searches=8,
        query_engine=None,
        *,
        state=None,
        service=None,
        vision=None,
    ):
        self.state = state or RunState(
            ClaimInput("legacy", ""),
            load_settings(
                overrides={
                    "search": search_config or {},
                    "fetch": fetch_config or {},
                    "agent": {"max_searches": max_searches},
                }
            ),
        )
        self.service = service if state is not None else RetrievalService(self.state.cfg)
        self.query_engine = query_engine
        self.vision = vision

    @property
    def search_client(self):
        return self.service.search_client

    @search_client.setter
    def search_client(self, v):
        self.service.search_client = v

    @property
    def fetcher(self):
        return self.service.fetcher

    @fetcher.setter
    def fetcher(self, v):
        self.service.fetcher = v

    @property
    def search_count(self):
        return self.state.budget.used["search_actions"]

    @property
    def fetch_count(self):
        return self.state.budget.used["fetch_attempts"]

    def reset(self, claim=""):
        self.state = RunState(ClaimInput("legacy", claim), self.state.cfg)

    def execute(self, tool_name, arguments):
        state = self.state

        def progress():
            return {
                (e.origin_group, e.kind, e.snapshot_id if e.kind != "snippet" else "")
                for e in state.store.items.values()
            }

        before = progress()
        try:
            a = Action(name=tool_name, arguments=arguments)
            args = a.arguments
            state.budget.check()
            if tool_name == "verify_image" and not state.images:
                raise Stop("image_missing")
            if tool_name not in allowed_actions(state):
                raise Stop("action_blocked")
            part = args.get("subclaim_id", "main")
            if part != "main" and part not in state.pending:
                raise Stop("invalid_subclaim")
            if tool_name == "submit_verdict":
                if args["verdict"] != "Unverifiable" and not args["citations"]:
                    raise Stop("missing_citations")
                if any(c["evidence_id"] not in state.store.items for c in args["citations"]):
                    raise Stop("invalid_citation")
                data = args
            elif tool_name == "web_search":
                if (
                    state.cfg["retrieval"]["backend"] == "online"
                    and not state.budget.left()["search_attempts"]
                ):
                    raise Stop("budget_exhausted")
                plan = plan_queries(
                    state, args["query"], self.query_engine, args["missing_fact"], part
                )
                data = self.service.retrieve(plan, state, num_results=args["num_results"])
                if data.status == "error":
                    raise Stop(state.last_error or "provider_error")
            elif tool_name == "fetch_page_content":
                sid = args.get("source_id") or next(
                    (k for k, v in state.store.sources.items() if v == args.get("url")), None
                )
                data = self.service.fetch(state, sid, part)
            else:
                key = args.get("image_id")
                if not key and len(state.images) == 1:
                    key = next(iter(state.images))
                if key not in state.images:
                    raise Stop("image_missing")
                if self.vision is None:
                    raise Stop("vision_unavailable")
                data = attempt(
                    state,
                    "vision_calls",
                    "verify_image",
                    lambda t: self.vision(state, key, args["focus"], t),
                )
                state.successful_checks += 1
            return ToolResult(
                tool_name=tool_name, success=True, data=data, new_evidence=len(progress() - before)
            )
        except ValidationError:
            code = "invalid_action"
        except Stop as exc:
            code = str(exc)
        except Exception:
            code = "tool_error"
        return ToolResult(tool_name=tool_name, success=False, error=code)
