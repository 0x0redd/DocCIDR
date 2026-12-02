#!/usr/bin/env python
"""Django command-line utility. Run the API with:  python manage.py runserver --noreload 8000"""
import os
import sys


def main() -> None:
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")
    from django.core.management import execute_from_command_line

    execute_from_command_line(sys.argv)


if __name__ == "__main__":
    main()
