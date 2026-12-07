
import os
from contextlib import contextmanager

from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.memory import InMemorySaver

from backend.graph import build_graph


# Local development fallback
memory_saver = InMemorySaver()


@contextmanager
def get_graph():

    database_url = os.getenv("DATABASE_URL")

    if database_url:

        with PostgresSaver.from_conn_string(
            database_url
        ) as saver:

            yield build_graph(saver)

    else:

        yield build_graph(memory_saver)
