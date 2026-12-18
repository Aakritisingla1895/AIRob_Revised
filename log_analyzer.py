import argparse
from pyspark.sql import SparkSession
from apache_access_log import parse_apache_log_line
def main():
    p=argparse.ArgumentParser();p.add_argument('log_file');a=p.parse_args()
    spark=SparkSession.builder.master('local[*]').appName('Log Analyzer').getOrCreate()
    try:
        def parse(line):
            try: return [parse_apache_log_line(line)]
            except ValueError: return []
        logs=spark.sparkContext.textFile(a.log_file).flatMap(parse).cache()
        if logs.isEmpty(): print('No valid log records');return
        print('Content size:',logs.map(lambda x:x.content_size).stats())
        print('Response codes:',logs.map(lambda x:(x.response_code,1)).reduceByKey(lambda a,b:a+b).collect())
        print('Top endpoints:',logs.map(lambda x:(x.endpoint,1)).reduceByKey(lambda a,b:a+b).takeOrdered(10,key=lambda x:-x[1]))
    finally: spark.stop()
if __name__=='__main__':main()
