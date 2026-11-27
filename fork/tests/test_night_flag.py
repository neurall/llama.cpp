"""run.py night_early: the night flag holds until the hour written in it (user 2026-11-27 "silent mode till 10am"), NIGHT_END_H when empty.
run: python3 fork/tests/test_night_flag.py   (no GPU; imports run.py)"""
import importlib.util, os, tempfile, time, unittest

RUN_PY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "run.py")
_spec = importlib.util.spec_from_file_location("run_mod", RUN_PY)
run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run)


def at(h, m=0, day=0):
    lt = time.localtime()
    return time.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday + day, h, m, 0, 0, 0, -1))


class NightFlag(unittest.TestCase):
    def flag(self, txt, set_at):
        f = tempfile.NamedTemporaryFile("w", delete=False); f.write(txt); f.close()
        os.utime(f.name, (set_at, set_at)); run.NIGHT_FLAG = f.name
        return f.name

    def test_hour_in_flag_after_midnight(self):
        self.flag("10", at(7, 5))
        self.assertTrue(run.night_early(at(9, 59)))
        self.assertFalse(run.night_early(at(10, 1)))

    def test_empty_flag_set_in_evening_ends_next_10(self):
        self.flag("", at(20, 40))
        self.assertTrue(run.night_early(at(9, 59, 1)))
        self.assertFalse(run.night_early(at(10, 1, 1)))


if __name__ == "__main__":
    unittest.main()
