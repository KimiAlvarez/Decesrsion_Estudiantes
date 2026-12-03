# Hallazgos del EDA (generado automaticamente, solo conjunto de entrenamiento)

- Filas de entrenamiento: **8400** | desercion: **22.0%** | nulos: **0**.
- Variables continuas: 14; binarias: 4; categoricas: program, gender.

## Colas pesadas (|asimetria| > 1, continuas)
- `commute_km`: asimetria 2.97 -> 0.27 tras log(1+x); atipicos IQR 7.1%
- `ai_tool_hours_week`: asimetria 2.70 -> 0.77 tras log(1+x); atipicos IQR 6.2%
- `lms_logins_week`: asimetria 2.25 -> 0.36 tras log(1+x); atipicos IQR 4.3%
- `age_at_enrollment`: asimetria 1.93 -> 1.47 tras log(1+x); atipicos IQR 5.0%
- `part_time_job_hours`: asimetria 1.58 -> -0.22 tras log(1+x); atipicos IQR 6.2%

## Mayor correlacion lineal con la desercion (Pearson, train)
- `sem2_gpa`: r(dropout)=-0.612 | r(final_gpa)=0.930
- `sem1_gpa`: r(dropout)=-0.585 | r(final_gpa)=0.921
- `study_hours_week`: r(dropout)=-0.511 | r(final_gpa)=0.690
- `attendance_pct`: r(dropout)=-0.477 | r(final_gpa)=0.543
- `sem1_credits_passed_pct`: r(dropout)=-0.459 | r(final_gpa)=0.708
- `admission_score`: r(dropout)=-0.303 | r(final_gpa)=0.514

## Desercion por grupo
- Programas: de 19.7% a 23.0% (tasa global 22.0%).
- `international`: 21.7% (=0) vs 24.1% (=1)
- `first_generation`: 20.4% (=0) vs 25.8% (=1)
- `scholarship`: 25.0% (=0) vs 13.1% (=1)
- `tuition_debt`: 20.3% (=0) vs 31.8% (=1)

## Atipicos (regla 1.5 x IQR) - top 5
- `commute_km`: 7.1%
- `part_time_job_hours`: 6.2%
- `ai_tool_hours_week`: 6.2%
- `age_at_enrollment`: 5.0%
- `lms_logins_week`: 4.3%
