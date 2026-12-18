"""pool_ledger.py --races: a copy is charged to the thread that queued it (2026-12-17). Before, every copy was charged to CUDA's callback thread, so a graph's own
input copies and poison fills were 33774 false races (rel_kf rg8g-qwen38-14k ledger) and a real upload into a lent window would have drowned in them."""
import importlib.util, os, unittest

spec = importlib.util.spec_from_file_location("pool_ledger", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pool_ledger.py"))
pl = importlib.util.module_from_spec(spec); spec.loader.exec_module(pl)


def row(t, th, kind, rw, st, lo, hi, who="", card="CUDA0"):
    return (t, th, card, kind, rw, st, lo, hi, who)


def graph(t0=10, t1=100, lo=0, hi=1000):
    """a graph of thread t1 lent [lo, hi) from t0 to t1"""
    return [row(t0, "t1", "lend", "rw", "start", lo, hi, "graph 2 tokens"), row(t1, "t1", "graph-done", "rw", "done", lo, hi)]


def copy(t, queuer, lo, hi, name, queue_line=True):
    """one copy as the CUDA hook logs it: queued on its thread, started and ended on the callback thread t2"""
    who = f"{name} queued {t} ptr 0x{lo:x}"
    q = [row(t, queuer, "dma-queue", "o", "once", lo, hi, who)] if queue_line else []
    return q + [row(t + 1, "t2", "dma-start", "w", "start", lo, hi, who), row(t + 2, "t2", "dma-done", "w", "done", lo, hi, who)]


def races(rows):
    return pl.races(sorted(rows, key=lambda r: r[0]))


class Races(unittest.TestCase):
    def test_graph_own_inputs_and_fill_are_no_race(self):
        rows = graph() + copy(20, "t1", 0, 64, "CUDA0#inp_pos#0") + copy(30, "t1", 64, 4194368, "") + [row(25, "t1", "fill", "w", "once", 0, 900, "GRPH serial 1")]
        self.assertEqual(races(rows), [])

    def test_upload_thread_copy_into_lend_is_a_race(self):
        bad = races(graph() + copy(40, "up-w0", 100, 200, "moe_cache_3.17"))
        self.assertTrue(bad, "an upload thread's copy into a lent window must be reported")
        self.assertIn("by up-w0", bad[0][2])

    def test_copy_without_queue_line_stays_suspect(self):
        # ledgers before the queue line: the writer is unknown, so it is reported (fail closed), as the old checker did
        self.assertTrue(races(graph() + copy(40, "t1", 100, 200, "CUDA0#leaf_3#0", queue_line=False)))

    def test_copy_outside_the_window_or_bytes_is_no_race(self):
        rows = graph(10, 100, 0, 1000) + copy(150, "up-w0", 100, 200, "moe_cache_1.2") + copy(40, "up-w0", 2000, 3000, "moe_cache_1.3")
        self.assertEqual(races(rows), [])

    def test_upload_window_crossing_a_lend_is_a_race(self):
        rows = graph(10, 100, 0, 1000) + [row(5, "up-w1", "up-start", "w", "start", 500, 600, "L3 e7 block 4 class 1"),
                                          row(50, "up-w1", "up-done", "w", "done", 500, 600, "L3 e7 block 4 class 1")]
        self.assertTrue(races(rows))

    def test_two_cards_do_not_mix(self):
        # CUDA0's lend does not cover CUDA1's bytes at the same offsets
        rows = graph() + [row(40, "up-w0", "dma-queue", "o", "once", 100, 200, "x queued 40 ptr 1", card="CUDA1"),
                          row(41, "t3", "dma-start", "w", "start", 100, 200, "x queued 40 ptr 1", card="CUDA1")]
        self.assertEqual(races(rows), [])

if __name__ == "__main__":
    unittest.main()
