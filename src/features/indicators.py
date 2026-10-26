"""Справочник показателей: смысл и тип диапазона допустимых значений."""

DESCRIPTION = {
    "lit_adult": "грамотность взрослых 15+, %",
    "exp_gdp": "госрасходы на образование, % ВВП",
    "exp_gov": "расходы на образование, % всех госрасходов",
    "enr_preprim": "охват дошкольным образованием (валовой), %",
    "enr_prim": "охват начальным образованием (валовой), %",
    "enr_sec": "охват средним образованием (валовой), %",
    "enr_ter": "охват высшим образованием (валовой), %",
    "compl_prim": "завершение начальной школы, %",
    "compl_lowsec": "завершение неполной средней школы, %",
    "out_school": "дети вне школы, % детей начального школьного возраста",
    "ptr_prim": "учеников на учителя, начальная школа",
    "ptr_sec": "учеников на учителя, средняя школа",
    "teach_trained": "учителя начальной школы с подготовкой, %",
    "gpi": "гендерный паритет охвата (девочки / мальчики)",
}

# тип диапазона из params.yaml → quality.ranges
RANGE_TYPE = {
    "lit_adult": "percent",
    "out_school": "percent",
    "teach_trained": "percent",
    "enr_preprim": "gross_enrolment",
    "enr_prim": "gross_enrolment",
    "enr_sec": "gross_enrolment",
    "enr_ter": "gross_enrolment",
    "compl_prim": "gross_enrolment",   # валовой показатель завершения тоже может превышать 100 %
    "compl_lowsec": "gross_enrolment",
    "ptr_prim": "pupil_teacher",
    "ptr_sec": "pupil_teacher",
    "exp_gdp": "exp_gdp",
    "exp_gov": "exp_gov",
    "gpi": "gpi",
}

# показатели в процентных пунктах — для них проверяется скачок за год
PP_INDICATORS = [k for k, v in RANGE_TYPE.items() if v in ("percent", "gross_enrolment")]


def indicator_columns(params: dict) -> list:
    return list(params["download"]["indicators"].values())
