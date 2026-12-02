import logging
import sys
import threading

from django.apps import AppConfig
from django.conf import settings

log = logging.getLogger(__name__)


class ApiConfig(AppConfig):
    name = "api"

    def ready(self) -> None:
        if not settings.CID_PRELOAD or "runserver" not in sys.argv:
            return
        threading.Thread(target=self._preload, daemon=True).start()

    @staticmethod
    def _preload() -> None:
        from cid.bert_model import bert_available, get_bert
        from cid.zheng_model import get_zheng, zheng_available

        for name, ok_fn, get_fn in (("zheng", zheng_available, get_zheng), ("bert", bert_available, get_bert)):
            ok, detail = ok_fn()
            if not ok:
                log.warning("preload %s skipped: %s", name, detail)
                continue
            try:
                get_fn()
                log.info("preload %s done", name)
            except Exception:  # noqa: BLE001
                log.exception("preload %s failed", name)
