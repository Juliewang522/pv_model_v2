import psycopg2
import pandas as pd
from datetime import datetime, timedelta
from typing import Tuple, Optional


class PGSQLDataFetcher:
    """PostgreSQL数据获取器(predict环节)
       1.获取实时数据，提供模型的输入数据
       2.获取指定数据，提供真实值和预测值做对比
    """

    def __init__(self, host="192.168.10.4", port="5432", dbname="ems",
                 user="LNP", password="lnp@timescaledb"):
        """初始化数据库连接"""
        self.conn = psycopg2.connect(
            host=host,
            port=port,
            dbname=dbname,
            user=user,
            password=password
        )

    def _get_inverter_detail_sql(self, limit_num: int, station_id: str, sncode: str) -> str:
        """获取单个逆变器详细数据的SQL"""
        return f"""
        SELECT *
        FROM (  
            WITH base AS (
                SELECT
                    date_bin ( '15 minutes', tm.report_time, TIMESTAMP '2025-01-01' ) AS time_stamp,
                    tm.sncode AS inverter_code,
                    s."name",
                    tm.attribute,
                    NULLIF(tm.value,'')::numeric AS val
                FROM iot.pvs_inv_tm tm
                LEFT JOIN pvs.solar_inverter i ON tm.sncode = i.inverter_code
                LEFT JOIN pvs.solar_station s ON s.id = i.station_id
                WHERE tm.report_time >= NOW() - INTERVAL '5 days' 
                  AND s."id" = {station_id}
                  AND tm."sncode" = '{sncode}'
                  AND tm.attribute IN (
                      'grid_u_ab','grid_u_ca','grid_u_bc',
                      'grid_u_a','grid_u_c','grid_u_b',
                      'grid_i_a','grid_i_c','grid_i_b',
                      'fac','pac','pf','dc_total_p','rac',
                      'temp','eff','co2','eac_today'
                  )
            )
            SELECT
              time_stamp,
              inverter_code,
              AVG(val) FILTER (WHERE attribute='co2')        AS co2,
              AVG(val) FILTER (WHERE attribute='dc_total_p') AS dc_total_p,
              AVG(val) FILTER (WHERE attribute='eac_today')  AS eac_today,
              AVG(val) FILTER (WHERE attribute='eff')        AS eff,
              AVG(val) FILTER (WHERE attribute='fac')        AS fac,
              AVG(val) FILTER (WHERE attribute='grid_i_a')   AS grid_i_a,
              AVG(val) FILTER (WHERE attribute='grid_i_c')   AS grid_i_c,
              AVG(val) FILTER (WHERE attribute='grid_i_b')   AS grid_i_b,
              AVG(val) FILTER (WHERE attribute='grid_u_a')   AS grid_u_a,
              AVG(val) FILTER (WHERE attribute='grid_u_ab')  AS grid_u_ab,
              AVG(val) FILTER (WHERE attribute='grid_u_b')   AS grid_u_b,
              AVG(val) FILTER (WHERE attribute='grid_u_bc')  AS grid_u_bc,
              AVG(val) FILTER (WHERE attribute='grid_u_c')   AS grid_u_c,
              AVG(val) FILTER (WHERE attribute='grid_u_ca')  AS grid_u_ca,
              AVG(val) FILTER (WHERE attribute='pac')        AS pac,
              AVG(val) FILTER (WHERE attribute='pf')         AS pf,
              AVG(val) FILTER (WHERE attribute='rac')        AS rac,
              AVG(val) FILTER (WHERE attribute='temp')       AS temp
            FROM base
            GROUP BY time_stamp, inverter_code
            ORDER BY time_stamp DESC
            LIMIT {limit_num}
        ) sub
        ORDER BY time_stamp ASC;
        """

    def _get_station_power_sql(self, limit_num: int, station_id: str) -> str:
        """获取电站总功率的SQL"""
        return f"""
        SELECT *
        FROM (
            with base AS(
                SELECT
                  tm.report_time,
                  round(SUM(tm.value::numeric), 2) AS pac_sum
                FROM
                  iot.pvs_inv_tm tm
                  LEFT JOIN pvs.solar_inverter i ON tm.sncode = i.inverter_code
                  LEFT JOIN pvs.solar_station s ON s.id = i.station_id
                WHERE tm.report_time >= NOW() - INTERVAL '2 days' 
                      AND s."id" = {station_id}
                      AND tm.attribute ='pac'
                      AND tm.sncode <> '1024A6635644'
                GROUP BY tm.report_time
            )
            SELECT
                date_bin ('15 minutes', report_time, TIMESTAMP '2025-01-01') AS time_stamp,
                ROUND(AVG(pac_sum), 2) AS pac_y
            FROM base
            GROUP BY time_stamp
            ORDER BY time_stamp DESC
            LIMIT {limit_num}
        ) sub
        ORDER BY time_stamp ASC;
        """

    def _get_cumulative_energy_sql(self, station_id: str) -> str:
        """获取电站当前累计发电量的SQL"""
        return f"""
        SELECT
          tm.report_time,
          round(SUM(tm.value::numeric), 2) AS eac_sum
        FROM
          iot.pvs_inv_tm tm
          LEFT JOIN pvs.solar_inverter i ON tm.sncode = i.inverter_code
          LEFT JOIN pvs.solar_station s ON s.id = i.station_id
        WHERE tm.report_time >= NOW() - INTERVAL '10 minutes' 
              AND s."id" = {station_id}
              AND tm.attribute ='eac_today'
              AND tm.sncode <> '1024A6635644'
        GROUP BY tm.report_time
        ORDER BY tm.report_time DESC
        LIMIT 1
        """

    def _get_inverter_15min__detail_data(self, limit_num: int, sncode: str, start_date: str, end_date: str,
                                     end_hour: int = 19, end_minute: int = 30) -> str:
        """获取电站15分钟间隔功率数据的SQL（来自growatt_target的sql_merge）"""
        return f"""
        SELECT *
        FROM (
            WITH time_windows AS (
                SELECT 
                    generate_series(
                        '{start_date} 05:00:00'::timestamp,
                        '{end_date} 19:30:00'::timestamp,
                        '15 minutes'::interval
                    ) AS window_start
            ),
            filtered_windows AS (
                SELECT 
                    window_start,
                    window_start + INTERVAL '15 minutes' AS window_end
                FROM time_windows
                WHERE 
                    EXTRACT(HOUR FROM window_start) >= 5
                    AND (
                        EXTRACT(HOUR FROM window_start) < 19
                        OR (EXTRACT(HOUR FROM window_start) = 19 AND EXTRACT(MINUTE FROM window_start) <= 30)
                    )
            ),
            raw_inv_data AS (
                SELECT 
                    DATE_TRUNC('hour', tm.report_time) AS hour,
                    (EXTRACT(MINUTE FROM tm.report_time)::int / 15) * 15 AS minute_group,
                    tm.report_time,
                    tm.sncode,
                    tm.attribute,
                    NULLIF(tm.value, '')::numeric AS val
                FROM 
                    iot.pvs_inv_tm tm
                WHERE 
                    tm.sncode = '{sncode}'
                    AND tm.sncode <> '1024A6635644'
                    AND tm.report_time >= '{start_date} 00:00:00'
                    AND tm.report_time < '{end_date} {end_hour:02d}:{end_minute:02d}:00'::timestamp + INTERVAL '15 minutes'
                    AND tm.attribute IN (
                      'grid_u_ab','grid_u_ca','grid_u_bc',
                      'fac','dc_total_p','rac',
                      'temp','eff','eac_today','pac',
                      'grid_i_a','grid_i_b','grid_i_c'
                      )
            ),
            windowed_avg AS (
                SELECT
                    (hour + (minute_group * INTERVAL '1 minute')) AS time_stamp,
                    sncode AS inverter_code,
                    AVG(val) FILTER (WHERE attribute='grid_u_bc')  AS grid_u_bc,
                    AVG(val) FILTER (WHERE attribute='grid_u_ca')  AS grid_u_ca,
                    AVG(val) FILTER (WHERE attribute='grid_i_a')   AS grid_i_a,
                    AVG(val) FILTER (WHERE attribute='grid_i_c')   AS grid_i_c,
                    AVG(val) FILTER (WHERE attribute='grid_i_b')   AS grid_i_b,
                    AVG(val) FILTER (WHERE attribute='pac')        AS pac
                FROM
                    raw_inv_data
                GROUP BY
                    inverter_code, hour, minute_group
            )
            SELECT
                fw.window_start AS time_stamp,
                inv.inverter_code,
                ROUND(COALESCE(wa.grid_u_bc, 0), 2) AS grid_u_bc,
                ROUND(COALESCE(wa.grid_u_ca, 0), 2) AS grid_u_ca,
                ROUND(COALESCE(wa.grid_i_a, 0), 2) AS grid_i_a,
                ROUND(COALESCE(wa.grid_i_b, 0), 2) AS grid_i_b,
                ROUND(COALESCE(wa.grid_i_c, 0), 2) AS grid_i_c,
                ROUND(COALESCE(wa.pac, 0) , 2) AS pac  
            FROM filtered_windows fw
            CROSS JOIN (SELECT DISTINCT inverter_code FROM windowed_avg) inv
            LEFT JOIN windowed_avg wa 
                ON fw.window_start = wa.time_stamp 
                AND inv.inverter_code = wa.inverter_code
            WHERE fw.window_start <= '{end_date} {end_hour:02d}:{end_minute:02d}:00'
            ORDER BY inv.inverter_code, fw.window_start DESC
            LIMIT {limit_num}
        ) sub
        ORDER BY time_stamp;
        """

    def _get_inverter_15min__detail_data_add(self, limit_num: int, sncode: str, start_date: str, end_date: str,
                                     end_hour: int = 19, end_minute: int = 30) -> str:
        """获取电站15分钟间隔功率数据的SQL（来自growatt_target的sql_merge）"""
        return f"""
        SELECT *
        FROM (
            WITH time_windows AS (
                SELECT 
                    generate_series(
                        '{start_date} 00:00:00'::timestamp,
                        '{end_date} 23:45:00'::timestamp,
                        '15 minutes'::interval
                    ) AS window_start
            ),
            filtered_windows AS (
                SELECT 
                    window_start,
                    window_start + INTERVAL '15 minutes' AS window_end
                FROM time_windows
                WHERE 
                    EXTRACT(HOUR FROM window_start) >= 0
                    AND (
                        EXTRACT(HOUR FROM window_start) < 23
                        OR (EXTRACT(HOUR FROM window_start) = 23 AND EXTRACT(MINUTE FROM window_start) <= 45)
                    )
            ),
            raw_inv_data AS (
                SELECT 
                    DATE_TRUNC('hour', tm.report_time) AS hour,
                    (EXTRACT(MINUTE FROM tm.report_time)::int / 15) * 15 AS minute_group,
                    tm.report_time,
                    tm.sncode,
                    tm.attribute,
                    NULLIF(tm.value, '')::numeric AS val
                FROM 
                    iot.pvs_inv_tm tm
                WHERE 
                    tm.sncode = '{sncode}'
                    AND tm.sncode <> '1024A6635644'
                    AND tm.report_time >= '{start_date} 00:00:00'
                    AND tm.report_time < '{end_date} {end_hour:02d}:{end_minute:02d}:00'::timestamp + INTERVAL '15 minutes'
                    AND tm.attribute IN (
                      'grid_u_ab','grid_u_ca','grid_u_bc',
                      'grid_u_a','grid_u_c','grid_u_b',
                      'grid_i_a','grid_i_c','grid_i_b',
                      'fac','pac','pf','dc_total_p','rac',
                      'temp','eff','co2','eac_today'
                      )
            ),
            windowed_avg AS (
                SELECT
                    (hour + (minute_group * INTERVAL '1 minute')) AS time_stamp,
                    sncode AS inverter_code,
                    ROUND(COALESCE(AVG(val) FILTER (WHERE attribute='dc_total_p'), 0), 2) AS dc_total_p,
                    ROUND(COALESCE(AVG(val) FILTER (WHERE attribute='eac_today'), 0), 2)  AS eac_today,
                    ROUND(COALESCE(AVG(val) FILTER (WHERE attribute='eff'), 0), 2)        AS eff,
                    ROUND(COALESCE(AVG(val) FILTER (WHERE attribute='fac'), 0), 2)        AS fac,
                    ROUND(COALESCE(AVG(val) FILTER (WHERE attribute='grid_i_a'), 0), 2)   AS grid_i_a,
                    ROUND(COALESCE(AVG(val) FILTER (WHERE attribute='grid_i_c'), 0), 2)   AS grid_i_c,
                    ROUND(COALESCE(AVG(val) FILTER (WHERE attribute='grid_i_b'), 0), 2)   AS grid_i_b,
                    ROUND(COALESCE(AVG(val) FILTER (WHERE attribute='grid_u_a'), 0), 2)   AS grid_u_a,
                    ROUND(COALESCE(AVG(val) FILTER (WHERE attribute='grid_u_ab'), 0), 2)  AS grid_u_ab,
                    ROUND(COALESCE(AVG(val) FILTER (WHERE attribute='grid_u_b'), 0), 2)   AS grid_u_b,
                    ROUND(COALESCE(AVG(val) FILTER (WHERE attribute='grid_u_bc'), 0), 2)  AS grid_u_bc,
                    ROUND(COALESCE(AVG(val) FILTER (WHERE attribute='grid_u_c'), 0), 2)   AS grid_u_c,
                    ROUND(COALESCE(AVG(val) FILTER (WHERE attribute='grid_u_ca'), 0), 2)  AS grid_u_ca,
                    ROUND(COALESCE(AVG(val) FILTER (WHERE attribute='pac'), 0), 2)        AS pac,
                    ROUND(COALESCE(AVG(val) FILTER (WHERE attribute='pf'), 0), 2)         AS pf,
                    ROUND(COALESCE(AVG(val) FILTER (WHERE attribute='rac'), 0), 2)        AS rac,
                    ROUND(COALESCE(AVG(val) FILTER (WHERE attribute='temp'), 0), 2)       AS temp
                FROM
                    raw_inv_data
                GROUP BY
                    inverter_code, hour, minute_group
            )
            SELECT
                fw.window_start AS time_stamp,
                inv.inverter_code,
                
                ROUND(COALESCE(wa.grid_i_a, 0), 2)   AS grid_i_a,
                ROUND(COALESCE(wa.grid_i_b, 0), 2)   AS grid_i_b,
                ROUND(COALESCE(wa.grid_i_c, 0), 2)   AS grid_i_c,
                
                ROUND(COALESCE(wa.grid_u_a, 0), 2)   AS grid_u_a,
                ROUND(COALESCE(wa.grid_u_b, 0), 2)   AS grid_u_b,
                ROUND(COALESCE(wa.grid_u_c, 0), 2)   AS grid_u_c,
                
                ROUND(COALESCE(wa.grid_u_ab, 0), 2)  AS grid_u_ab,
                ROUND(COALESCE(wa.grid_u_bc, 0), 2)  AS grid_u_bc,
                ROUND(COALESCE(wa.grid_u_ca, 0), 2)  AS grid_u_ca,
                
                -- 功率因素与功率
                ROUND(COALESCE(wa.pf, 0), 2)         AS pf,
                ROUND(COALESCE(wa.fac, 0), 2)        AS fac,
                ROUND(COALESCE(wa.rac, 0), 2)        AS rac,
                ROUND(COALESCE(wa.pac, 0), 2)        AS pac,
                
                -- 直流功率、发电量、效率、温度
                ROUND(COALESCE(wa.dc_total_p, 0), 2) AS dc_total_p,
                ROUND(COALESCE(wa.eac_today, 0), 2)  AS eac_today,
                ROUND(COALESCE(wa.eff, 0), 2)        AS eff,
                ROUND(COALESCE(wa.temp, 0), 2)       AS temp
            FROM filtered_windows fw
            CROSS JOIN (SELECT DISTINCT inverter_code FROM windowed_avg) inv
            LEFT JOIN windowed_avg wa 
                ON fw.window_start = wa.time_stamp 
                AND inv.inverter_code = wa.inverter_code
            WHERE fw.window_start <= '{end_date} {end_hour:02d}:{end_minute:02d}:00'
            ORDER BY inv.inverter_code, fw.window_start DESC
            LIMIT {limit_num}
        ) sub
        ORDER BY time_stamp;
        """

    """
    SELECT si.inverter_code 
    FROM pvs.solar_inverter si 
    WHERE si.station_id = '{station_id}'
    """


    def _get_station_power_15min_sql(self, station_id: str, limit_num: int, start_date: str, end_date: str,
                                     end_hour: int = 19, end_minute: int = 30) -> str:
        """获取电站15分钟间隔功率数据的SQL（来自growatt_target的sql_merge）"""
        return f"""
        SELECT *
        FROM (
            WITH time_windows AS (
                SELECT 
                    generate_series(
                        '{start_date} 00:00:00'::timestamp,
                        '{end_date} 23:45:00'::timestamp,
                        '15 minutes'::interval
                    ) AS window_start
            ),
            filtered_windows AS (
                SELECT 
                    window_start,
                    window_start + INTERVAL '15 minutes' AS window_end
                FROM time_windows
                WHERE 
                    EXTRACT(HOUR FROM window_start) >= 0
                    AND (
                        EXTRACT(HOUR FROM window_start) < 23
                        OR (EXTRACT(HOUR FROM window_start) = 23 AND EXTRACT(MINUTE FROM window_start) <= 45)
                    )
            ),
            raw_inv_data AS (
                SELECT 
                    DATE_TRUNC('hour', tm.report_time) AS hour,
                    (EXTRACT(MINUTE FROM tm.report_time)::int / 15) * 15 AS minute_group,
                    tm.report_time,
                    tm.sncode,
                    tm.attribute,
                    NULLIF(tm.value, '')::numeric AS val
                FROM 
                    iot.pvs_inv_tm tm
                WHERE 
                    tm.sncode IN (
                        SELECT si.inverter_code 
                        FROM pvs.solar_inverter si 
                        WHERE si.station_id = '{station_id}'
                    )
                    AND tm.attribute IN ('eac_today','pac')
                    AND tm.sncode <> '1024A6635644'
                    AND tm.report_time >= '{start_date} 00:00:00'
                    AND tm.report_time < '{end_date} {end_hour:02d}:{end_minute:02d}:00'::timestamp + INTERVAL '15 minutes'
            ),
            windowed_avg AS (
                SELECT
                    sncode,
                    (hour + (minute_group * INTERVAL '1 minute')) AS window_start,
                    MAX(val) FILTER (WHERE attribute='eac_today')  AS eac_today,
                    AVG(val) FILTER (WHERE attribute='pac') AS pac
                FROM
                    raw_inv_data
                GROUP BY
                    sncode, hour, minute_group
            )
            SELECT
                fw.window_start AS time_stamp,
                ROUND(COALESCE(SUM(wa.eac_today), 0), 2) AS eac_today_y,
                ROUND(COALESCE(SUM(wa.pac), 0), 2) AS pac_y
            FROM
                filtered_windows fw
            LEFT JOIN windowed_avg wa ON fw.window_start = wa.window_start
            WHERE fw.window_start <= '{end_date} {end_hour:02d}:{end_minute:02d}:00'   -- 把最后一个窗口排除出去
            GROUP BY
                fw.window_start
            ORDER BY fw.window_start DESC
            LIMIT {limit_num}
        ) sub
        ORDER BY time_stamp;
        """

    def _get_station_power_with_timerange_sql(self, station_id: str, limit_num: int, start_date: str, end_date: str,
                                     end_hour: int = 19, end_minute: int = 30) -> str:
        """获取电站15分钟间隔功率数据的SQL（来自growatt_target的sql_merge）"""
        return f"""
        SELECT *
        FROM (
            WITH time_windows AS (
                SELECT 
                    generate_series(
                        '{start_date} 00:00:00'::timestamp,
                        '{end_date} 23:45:00'::timestamp,
                        '15 minutes'::interval
                    ) AS window_start
            ),
            filtered_windows AS (
                SELECT 
                    window_start,
                    window_start + INTERVAL '15 minutes' AS window_end
                FROM time_windows
                WHERE 
                    EXTRACT(HOUR FROM window_start) >= 0
                    AND (
                        EXTRACT(HOUR FROM window_start) < 23
                        OR (EXTRACT(HOUR FROM window_start) = 23 AND EXTRACT(MINUTE FROM window_start) <= 45)
                    )
            ),
            raw_inv_data AS (
                SELECT 
                    DATE_TRUNC('hour', tm.report_time) AS hour,
                    (EXTRACT(MINUTE FROM tm.report_time)::int / 15) * 15 AS minute_group,
                    tm.report_time,
                    tm.sncode,
                    tm.attribute,
                    NULLIF(tm.value, '')::numeric AS val
                FROM 
                    iot.pvs_inv_tm tm
                WHERE 
                    tm.sncode IN (
                        SELECT si.inverter_code 
                        FROM pvs.solar_inverter si 
                        WHERE si.station_id = '{station_id}'
                    )
                    AND tm.attribute IN ('eac_today','pac')
                    AND tm.sncode <> '1024A6635644'
                    AND tm.report_time >= '{start_date} 00:00:00'
                    AND tm.report_time < '{end_date} {end_hour:02d}:{end_minute:02d}:00'::timestamp + INTERVAL '15 minutes'
            ),
            windowed_avg AS (
                SELECT
                    sncode,
                    (hour + (minute_group * INTERVAL '1 minute')) AS window_start,
                    MAX(val) FILTER (WHERE attribute='eac_today')  AS eac_today,
                    AVG(val) FILTER (WHERE attribute='pac') AS pac
                FROM
                    raw_inv_data
                GROUP BY
                    sncode, hour, minute_group
            )
            SELECT
                fw.window_start AS time_stamp,
                ROUND(COALESCE(SUM(wa.eac_today), 0), 2) AS eac_today_y,
                ROUND(COALESCE(SUM(wa.pac), 0), 2) AS pac_y
            FROM
                filtered_windows fw
            LEFT JOIN windowed_avg wa ON fw.window_start = wa.window_start
            WHERE fw.window_start <= '{end_date} {end_hour:02d}:{end_minute:02d}:00'   -- 把最后一个窗口排除出去
            GROUP BY
                fw.window_start
            ORDER BY fw.window_start DESC
            LIMIT {limit_num}
        ) sub
        ORDER BY time_stamp;
        """

    def _get_inverter_detail_with_timerange_sql(self, limit_num: int, sncode: str,
                                            start_date: str, end_date: str,
                                            end_hour: int = 19, end_minute: int = 30) -> str:
        return f"""
        SELECT *
        FROM (
            WITH raw_inv_data AS (
                SELECT
                    DATE_TRUNC('hour', tm.report_time) AS hour,
                    (EXTRACT(MINUTE FROM tm.report_time)::int / 15) * 15 AS minute_group,
                    tm.report_time,
                    tm.sncode,
                    tm.attribute,
                    NULLIF(tm.value, '')::numeric AS val
                FROM iot.pvs_inv_tm tm
                LEFT JOIN pvs.solar_inverter i ON tm.sncode = i.inverter_code
                LEFT JOIN pvs.solar_station s ON s.id = i.station_id
                WHERE tm.report_time >= '{start_date} 00:00:00'
                  AND tm.report_time < '{end_date} {end_hour:02d}:{end_minute:02d}:00'::timestamp + INTERVAL '15 minutes'
                  AND tm."sncode" = '{sncode}'
                  AND tm.attribute IN (
                      'grid_u_ab','grid_u_ca','grid_u_bc',
                      'grid_u_a','grid_u_c','grid_u_b',
                      'grid_i_a','grid_i_c','grid_i_b',
                      'fac','pac','pf','dc_total_p','rac',
                      'temp','eff','co2','eac_today'
                  )
            ),
            filtered_data AS (
            SELECT
                hour,
                minute_group,
                sncode,
                attribute,
                val,
                (hour + (minute_group * INTERVAL '1 minute')) AS time_stamp
            FROM raw_inv_data
            WHERE 
                EXTRACT(HOUR FROM (hour + (minute_group * INTERVAL '1 minute'))) >= 0
                AND (
                    EXTRACT(HOUR FROM (hour + (minute_group * INTERVAL '1 minute'))) < 23
                    OR (
                        EXTRACT(HOUR FROM (hour + (minute_group * INTERVAL '1 minute'))) = 23
                        AND EXTRACT(MINUTE FROM (hour + (minute_group * INTERVAL '1 minute'))) <= 45
                    )
                )
            )
        
            SELECT
                time_stamp,
                sncode AS inverter_code,
                ROUND(COALESCE(AVG(val) FILTER (WHERE attribute='co2'), 0), 2)        AS co2,
                ROUND(COALESCE(AVG(val) FILTER (WHERE attribute='dc_total_p'), 0), 2) AS dc_total_p,
                ROUND(COALESCE(AVG(val) FILTER (WHERE attribute='eac_today'), 0), 2)  AS eac_today,
                ROUND(COALESCE(AVG(val) FILTER (WHERE attribute='eff'), 0), 2)        AS eff,
                ROUND(COALESCE(AVG(val) FILTER (WHERE attribute='fac'), 0), 2)        AS fac,
                ROUND(COALESCE(AVG(val) FILTER (WHERE attribute='grid_i_a'), 0), 2)   AS grid_i_a,
                ROUND(COALESCE(AVG(val) FILTER (WHERE attribute='grid_i_c'), 0), 2)   AS grid_i_c,
                ROUND(COALESCE(AVG(val) FILTER (WHERE attribute='grid_i_b'), 0), 2)   AS grid_i_b,
                ROUND(COALESCE(AVG(val) FILTER (WHERE attribute='grid_u_a'), 0), 2)   AS grid_u_a,
                ROUND(COALESCE(AVG(val) FILTER (WHERE attribute='grid_u_ab'), 0), 2)  AS grid_u_ab,
                ROUND(COALESCE(AVG(val) FILTER (WHERE attribute='grid_u_b'), 0), 2)   AS grid_u_b,
                ROUND(COALESCE(AVG(val) FILTER (WHERE attribute='grid_u_bc'), 0), 2)  AS grid_u_bc,
                ROUND(COALESCE(AVG(val) FILTER (WHERE attribute='grid_u_c'), 0), 2)   AS grid_u_c,
                ROUND(COALESCE(AVG(val) FILTER (WHERE attribute='grid_u_ca'), 0), 2)  AS grid_u_ca,
                ROUND(COALESCE(AVG(val) FILTER (WHERE attribute='pac'), 0), 2)        AS pac,
                ROUND(COALESCE(AVG(val) FILTER (WHERE attribute='pf'), 0), 2)         AS pf,
                ROUND(COALESCE(AVG(val) FILTER (WHERE attribute='rac'), 0), 2)        AS rac,
                ROUND(COALESCE(AVG(val) FILTER (WHERE attribute='temp'), 0), 2)       AS temp
            FROM filtered_data
            GROUP BY sncode, time_stamp
            ORDER BY time_stamp DESC
            LIMIT {limit_num}
        ) sub
        ORDER BY time_stamp ASC;
        """

    def fetch_inverter_detail_with_timerange(self, limit_num: int, sncode: str,
                                         start_date: str, end_date: str,
                                         end_hour: int = 23, end_minute: int = 59) -> pd.DataFrame:
        sql = self._get_inverter_detail_with_timerange_sql(limit_num, sncode, start_date, end_date, end_hour, end_minute)
        print(f"正在获取逆变器详细数据 ({start_date} 00:00 到 {end_date} {end_hour:02d}:{end_minute:02d})...")
        return pd.read_sql(sql, self.conn)

    def fetch_station_power_with_timerange_sql(self, limit_num: int, sncode: str,
                                         start_date: str, end_date: str,
                                         end_hour: int = 19, end_minute: int = 30) -> pd.DataFrame:
        sql = self._get_station_power_with_timerange_sql(limit_num, sncode,start_date, end_date, end_hour, end_minute)
        print(f"正在获取逆变器详细数据 ({start_date} 到 {end_date} {end_hour:02d}:{end_minute:02d})...")
        return pd.read_sql(sql, self.conn)

    def fetch_inverter_detail_data(self, limit_num: int, station_id: str, sncode: str) -> pd.DataFrame:
        """inv_feature--获取单个逆变器详细数据--version1.0"""
        sql = self._get_inverter_detail_sql(limit_num, station_id, sncode)
        print("正在获取逆变器详细数据...")
        return pd.read_sql(sql, self.conn)

    def fetch_station_power_data(self, limit_num: int, station_id: str) -> pd.DataFrame:
        """sta_pac--获取电站15分钟间隔功率数据--version1.0(同时刻采集)"""
        sql = self._get_station_power_sql(limit_num, station_id)
        print("正在获取电站功率数据...")
        return pd.read_sql(sql, self.conn)

    def fetch_cumulative_energy_data(self, station_id: str) -> float:
        """sta_eac--获取电站当前累计发电量--version1.0/2.0"""
        sql = self._get_cumulative_energy_sql(station_id)
        print("正在获取累计发电量数据...")
        eac = pd.read_sql(sql, self.conn)
        return eac["eac_sum"].iloc[0] if not eac.empty else 0.0

    def fetch_inverter_15min_detail_data(self, limit_num: int, sncode: str, start_date: str, end_date: str,
                                       end_hour: int = 19, end_minute: int = 30) -> pd.DataFrame:
        """inv_feature--获取单个逆变器详细数据--version2.0(间隔采集)"""
        sql = self._get_inverter_15min__detail_data_add(limit_num, sncode, start_date, end_date, end_hour, end_minute) # ！！！！！！！！！！
        print("正在获取逆变器详细数据...")
        return pd.read_sql(sql, self.conn)

    def fetch_station_15min_power_data(self, station_id: str, limit_num: int, start_date: str, end_date: str,
                                       end_hour: int = 19, end_minute: int = 30) -> pd.DataFrame:
        """sta_pac--获取电站15分钟间隔功率数据--version2.0(间隔采集)"""
        sql = self._get_station_power_15min_sql(station_id, limit_num, start_date, end_date, end_hour, end_minute)
        print(f"正在获取电站15分钟间隔功率数据 ({start_date} 到 {end_date})...")
        return pd.read_sql(sql, self.conn)

    def fetch_pgsql_data(self, limit_num: int, station_id: str, sncode: str) -> Tuple[pd.DataFrame, float]:

        print("开始获取数据...")

        # 获取累计发电量
        t0_energy = self.fetch_cumulative_energy_data(station_id)

        # 获取逆变器和电站数据
        inv = self.fetch_inverter_detail_data(limit_num, station_id, sncode)
        sta = self.fetch_station_power_data(limit_num, station_id)

        print("数据获取完成，正在合并...")

        # 合并数据
        merged = pd.merge(inv, sta, on='time_stamp', how='left', validate='one_to_one')
        merged.rename(columns={"time_stamp": "date"}, inplace=True)

        print(f"数据合并完成，共{len(merged)}行")
        return merged, t0_energy

    def fetch_pgsql_sta_data(self, station_id: str, limit_num: int , t0: str, sncode:str) -> Tuple[pd.DataFrame, float]:

        print("开始获取数据...")

        dt = datetime.strptime(t0, "%Y-%m-%d %H:%M:%S")

        # 获取电站功率数据，截止时间是t0不是19:30(跟取点个数相关)
        # 1- 时间范围更全且取值方式不一样
        # #inv = self.fetch_inverter_detail_with_timerange(limit_num, start_date = dt.date() - timedelta(days=3),
        #                                           end_date=dt.date(), end_hour=dt.hour, end_minute=dt.minute,sncode=sncode)
        # sta = self.fetch_station_power_with_timerange_sql(station_id, limit_num, start_date = dt.date() - timedelta(days=3),
        #                                           end_date=dt.date(), end_hour=dt.hour, end_minute=dt.minute)
        inv = self.fetch_inverter_15min_detail_data(limit_num, start_date = dt.date() - timedelta(days=3),
                                                  end_date=dt.date(), end_hour=dt.hour, end_minute=dt.minute,sncode=sncode)
        sta = self.fetch_station_15min_power_data(station_id, limit_num, start_date = dt.date() - timedelta(days=3),
                                                  end_date=dt.date(), end_hour=dt.hour, end_minute=dt.minute)

        t0_energy = sta["eac_today_y"].iloc[-1]
        sta = sta.drop(columns=["eac_today_y"], errors="ignore")

        cols_keep = [
            "time_stamp","inverter_code",
            'grid_i_a','grid_i_b','grid_i_c',
            'grid_u_a','grid_u_b','grid_u_c',
            "grid_u_ab", "grid_u_bc", "grid_u_ca",
            "pf","fac","rac","pac",
            "dc_total_p","eac_today","eff","temp"
        ]

        cols_keep2 = [
            "time_stamp","inverter_code",
            "dc_total_p","eac_today",
            'grid_i_a','grid_i_b','grid_i_c',
            'grid_u_a',"grid_u_ab",'grid_u_b',"grid_u_bc", 'grid_u_c',"grid_u_ca","pac","temp"

        ]
        cols_keep3 = [
            "time_stamp","inverter_code",
            "co2","dc_total_p","eac_today","eff",
            "fac","pac","pf","rac","temp",
        ]
        cols_keep4 = [
            "time_stamp","inverter_code",
            "fac","rac","eff","temp","dc_total_p","eac_today","pac"

        ]

        cols_keep_prod = [
            "time_stamp","inverter_code",
            'grid_i_a','grid_i_b','grid_i_c',
            'grid_u_a','grid_u_b', 'grid_u_c',
            "grid_u_ab","grid_u_bc","grid_u_ca",
            "dc_total_p","temp","eac_today","pac"
        ]

        inv = inv[cols_keep_prod]
        #   "fac","rac","eff","temp","dc_total_p","eac_today",
        # if station_id == 1:
        #     inv = inv.drop(columns=['grid_u_ab','grid_u_ca','grid_u_bc'])

        merged = pd.merge(inv, sta, on='time_stamp', how='left', validate='one_to_one')
        merged.rename(columns={"time_stamp": "date"}, inplace=True)

        sta.rename(columns={"time_stamp": "date"}, inplace=True)
        print(f"数据获取完成，共{len(sta)}行")
        return sta, merged, t0_energy

    def merge_prediction_with_real(self, pred_df: pd.DataFrame, station_id: str, limit_num: int) -> pd.DataFrame:
        """
        将预测DataFrame与真实数据合并
        """

         # 确保report_time是datetime类型
        pred_df = pred_df.copy()
        pred_df['report_time'] = pd.to_datetime(pred_df['report_time'])

        # 获取预测数据的时间范围
        start_date = pred_df['report_time'].min().strftime('%Y-%m-%d')
        end_date = pred_df['report_time'].max()
        end_date_str = end_date.strftime('%Y-%m-%d')
        end_hour = end_date.hour
        end_minute = end_date.minute

        print(f"预测数据时间范围: {start_date} 到 {end_date_str} {end_hour:02d}:{end_minute:02d}")

         # 获取真实数据,
        real_df = self.fetch_station_15min_power_data(station_id, limit_num,
                                                    start_date, end_date.date(), end_hour, end_minute)

        pred_df = (
            pred_df.pivot_table(
                index="report_time",
                columns="attribute",
                values="value"
            )
            .reset_index()
        )
        merged_df = pd.merge(pred_df, real_df, left_on='report_time',
                             right_on='time_stamp', how='left', validate='one_to_one').drop(columns=['time_stamp'])
        cols = ['report_time','pac', 'pac_y' ,'eac_today', 'eac_today_y']
        merged_df = merged_df[[c for c in cols if c in merged_df.columns]]
        return merged_df

    def close(self):
        """关闭数据库连接"""
        if self.conn:
            self.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


# 向后兼容的函数
def fetch_pgsql_data(limit_num: int, station_id: str, sncode: str) -> Tuple[pd.DataFrame, float]:
    """
    向后兼容的函数，保持原有接口不变
    """
    with PGSQLDataFetcher() as fetcher:
        return fetcher.fetch_pgsql_data(limit_num, station_id, sncode)


# 使用示例
if __name__ == '__main__':
    # 使用类的方式
    with PGSQLDataFetcher() as fetcher:
        # # 原有功能测试
        # merged, t0_energy = fetcher.fetch_pgsql_data(100, "1923271358890020865", "NHEUCKG08G")
        # print(f"合并数据行数: {len(merged)}, 累计发电量: {t0_energy}")

        # merged, t0_energy = fetcher.fetch_pgsql_sta_data(
        #     station_id="1963133351044857857",
        #     limit_num=156,
        #     t0 ="2025-09-09 08:30:00",
        #     sncode= "GR2539079574"
        # )

        c=2

    # 使用向后兼容函数的方式
    # merged, t0_energy = fetch_pgsql_data(100, "1923271358890020865", "NHEUCKG08G")