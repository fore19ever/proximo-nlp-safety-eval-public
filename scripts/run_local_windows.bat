@echo off
REM Activates your local Conda pytorch environment and runs the PUBLIC evaluation repo
call D:\env\python\conda\Scripts\activate.bat pytorch
python -m unittest discover -s tests -v
python -m src.evaluate
