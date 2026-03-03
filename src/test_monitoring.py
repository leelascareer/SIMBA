import logging
import watchtower
import boto3

# Initialize the CloudWatch logger
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("SIMBA-Test")

# Tell it where to send the logs
handler = watchtower.CloudWatchLogHandler(log_group="/aws/simba/app-logs")
logger.addHandler(handler)

print("📡 Sending test log to AWS...")
logger.info("Hello CloudWatch! SIMBA is checking in.")
print("✅ Check your CloudWatch console in 60 seconds.")