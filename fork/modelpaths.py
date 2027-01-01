"""the model list: models.ini names the files of each [acronym] (%(dir)s/NAME, %(dir2)s/NAME), cfg/config.ini, not in git, tells their folders"""
import configparser, os, tempfile


def read(here, default="/m"):
    """a ConfigParser of models.ini with the folders of config.ini: modelsdir = the folder of the models, [acronym] path = others, commas between them. FORK_MODELS_DIR goes before modelsdir"""
    own = configparser.ConfigParser(interpolation=None); f = os.path.join(here, "cfg", "config.ini")
    if os.path.exists(f):
        with open(f) as fh: own.read_string("[DEFAULT]\n" + fh.read())
    top = os.environ.get("FORK_MODELS_DIR") or own.defaults().get("modelsdir") or default
    cp = configparser.ConfigParser(defaults={"dir": top, **{f"dir{n}": top for n in range(2, 10)}})
    cp.read(os.path.join(here, "models.ini"))
    for s in own.sections():   # all else it says of a section goes before models.ini too: [hw] ssd
        for k in set(own[s]) - set(own.defaults()) - {"path"}:
            if not cp.has_section(s): cp.add_section(s)
            cp.set(s, k, own[s][k].replace("%", "%%"))
    for s in cp.sections():
        for n, folder in enumerate(own[s].get("path", "").split(",") if s in own else [], 1):
            if folder.strip(): cp.set(s, "dir" if n == 1 else f"dir{n}", folder.strip().replace("%", "%%"))
    return cp


if __name__ == "__main__":   # self-check
    with tempfile.TemporaryDirectory() as t:
        open(t + "/models.ini", "w").write("[a]\npath = %(dir)s/x.gguf\ndraft = %(dir2)s/d.gguf\n[b]\npath = %(dir)s/y.gguf\n")
        old = os.environ.pop("FORK_MODELS_DIR", None)
        assert read(t)["a"]["draft"] == "/m/d.gguf"   # no config.ini: all in one folder
        os.mkdir(t + "/cfg"); open(t + "/cfg/config.ini", "w").write("modelsdir = /models\n[a]\npath = /q, /drafts\n[gone]\npath = /z\n[hw]\nssd = 3gs\n")
        c = read(t); assert (c["a"]["path"], c["a"]["draft"], c["b"]["path"]) == ("/q/x.gguf", "/drafts/d.gguf", "/models/y.gguf") and c["hw"]["ssd"] == "3gs" and "gone" not in c
        os.environ["FORK_MODELS_DIR"] = "/e"; assert read(t)["b"]["path"] == "/e/y.gguf" and read(t)["a"]["path"] == "/q/x.gguf"
    print("modelpaths: passed")
