import logging
from typing import Literal, Optional

LEVEL = {
    "debug": logging.DEBUG,
    "info": logging.INFO,
    "warning": logging.WARNING,
    "error": logging.ERROR,
    "critical": logging.CRITICAL,
}


def setup_logger(
    filename: str = None,
    datefmt: Optional[str] = "%d/%m/%y-%H:%M:%S",
    level: Literal["debug", "info", "warning", "error", "critical"] = "info",
):
    if level not in list(LEVEL.keys()):
        logging.critical(
            "The level must be one of 'debug', 'info', 'warning', "
            "'error' or 'critical'"
        )
        raise ValueError(
            "The level must be one of 'debug', 'info', 'warning', "
            "'error' or 'critical'"
        )

    logging.basicConfig(
        format="[%(asctime)s %(name)s %(levelname)s]:\t %(message)s",
        datefmt=datefmt,
        level=LEVEL[level],
        filename=filename,
    )
    console_handler = logging.StreamHandler()
    console_handler.setLevel(LEVEL[level])
    formatter = logging.Formatter(
        "[%(asctime)s %(name)s %(levelname)s]:\t%(message)s",
        datefmt=datefmt,
    )
    console_handler.setFormatter(formatter)
    logging.getLogger("").addHandler(console_handler)
