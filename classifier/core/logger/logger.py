import logging
from typing import Literal, Optional

from datadog_api_client.v2 import Configuration

from classifier.core.logger.dd_handler import DDHandler

LEVEL = {
    "debug": logging.DEBUG,
    "info": logging.INFO,
    "warning": logging.WARNING,
    "error": logging.ERROR,
    "critical": logging.CRITICAL,
}


def setup_logger(
    logger_name: str,
    service_name: str,
    filename: str = None,
    datefmt: Optional[str] = "%d/%m/%y-%H:%M:%S",
    level: Literal["debug", "info", "warning", "error", "critical"] = "info",
    ddsource: str = "source1",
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
        format="[%(asctime)s %(name)s %(levelname)s]: %(message)s",
        datefmt=datefmt,
        level=LEVEL[level],
        filename=filename,
    )
    console_handler = logging.StreamHandler()
    console_handler.setLevel(LEVEL[level])
    formatter = logging.Formatter(
        "[%(asctime)s %(name)s %(levelname)s]: %(message)s",
        datefmt=datefmt,
    )
    console_handler.setFormatter(formatter)
    logging.getLogger("").addHandler(console_handler)

    configuration = Configuration()
    # logger = logging.getLogger(logger_name)
    # Logs to Datadog
    dd = DDHandler(configuration, service_name=service_name, ddsource=ddsource)
    dd.setLevel(level=LEVEL[level])
    dd.setFormatter(formatter)
    # logger.addHandler(dd)

    logging.getLogger("").addHandler(dd)
