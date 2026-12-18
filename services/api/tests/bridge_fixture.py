from hashlib import sha256
from io import BytesIO

import httpx
from PIL import Image

BASE_URL = "https://rail.eecs.berkeley.edu/datasets/bridge_release/raw/bridge_data_v2/"
TASK = "datacol2_robot_desk/fold_cloth"
DATE = f"{TASK}/25/2023-02-13_14-51-28"
EPISODE = f"{DATE}/raw/traj_group2/traj2"
OTHER_EPISODE = f"{DATE}/raw/traj_group2/traj10"


def jpeg(value):
    data = BytesIO()
    Image.new("RGB", (8, 8), (value, 0, 0)).save(data, "JPEG")
    return data.getvalue()


def listing(*children):
    links = "".join(f'<tr><td><a href="{name}">entry</a></td></tr>' for name in children)
    return f'<html><table><a href="?C=N;O=D">Name</a><a href="/parent/">Parent Directory</a>{links}</table></html>'.encode()


class BridgeFixture:
    def __init__(self, manifest_path, *, sizes=(3, 2), brightness_step=1):
        self.manifest_path = manifest_path
        self.requests = []
        self.statuses = {}
        extra = tuple(f"{DATE}/raw/traj_group2/traj{n}" for n in range(11, 11 + len(sizes) - 2))
        episodes = (EPISODE, OTHER_EPISODE, *extra)
        offsets = (0, 100) if brightness_step == 1 else tuple(5 * i for i in range(len(sizes)))
        self.frames = {
            f"{episode}/images0/im_{step}.jpg": jpeg(step * brightness_step + offset)
            for episode, count, offset in zip(episodes, sizes, offsets, strict=True)
            for step in range(count)
        }
        self.pages = {
            "": listing("datacol2_robot_desk/", "a_archive.tar.gz"),
            "datacol2_robot_desk/": listing("fold_cloth/"),
            f"{TASK}/": listing("25/"),
            f"{TASK}/25/": listing("2023-02-13_14-51-28/"),
            f"{DATE}/": listing("raw/"),
            f"{DATE}/raw/": listing("traj_group2/"),
            f"{DATE}/raw/traj_group2/": listing(*(path.rsplit("/", 1)[1] + "/" for path in reversed(episodes))),
        }
        for episode in episodes:
            self.pages[f"{episode}/"] = listing("images0/", "lang.txt", "obs_dict.pkl", "policy_out.pkl", "images1/")
            self.pages[f"{episode}/images0/"] = listing(
                *(path.rsplit("/", 1)[1] for path in reversed(self.frames) if path.startswith(episode + "/")),
                "../im_99.jpg", "//other.example/im_88.jpg", "https://other.example/im_77.jpg",
                "im_66.jpg?query", "%69m_55.jpg", "im_000.jpg", "im_44.JPG",
            )
        manifest_path.write_text("".join(f"{sha256(body).hexdigest()}  {path}\n" for path, body in self.frames.items()))

    def respond(self, request):
        assert str(request.url).startswith(BASE_URL)
        path = str(request.url).removeprefix(BASE_URL)
        self.requests.append(request)
        statuses = self.statuses.get(path)
        if statuses:
            return httpx.Response(statuses.pop(0), content=b"private upstream text", headers={"Location": "https://other.example/"})
        if path in self.frames:
            return httpx.Response(200, content=self.frames[path], headers={"Content-Type": "image/jpeg"})
        if path.endswith("/lang.txt"):
            return httpx.Response(200, content=b"fold the cloth\nconfidence: 0.8\n")
        assert path in self.pages, path
        return httpx.Response(200, content=self.pages[path], headers={"Content-Type": "text/html"})

    @property
    def transport(self):
        return httpx.MockTransport(self.respond)

    def install(self, monkeypatch):
        from app.repo import bridgedata

        factory = bridgedata.BridgeDataSource
        monkeypatch.setattr(
            bridgedata, "BridgeDataSource",
            lambda: factory(transport=self.transport, manifest_path=self.manifest_path),
        )
