import { Link } from "react-router-dom";
import { Compass } from "lucide-react";
import { Card, Empty } from "../components/ui";

export default function NotFound() {
  return (
    <Card>
      <Empty icon={Compass} title="Page not found" description="The page you requested does not exist or has moved."
        action={<Link to="/" className="link">Return to the dashboard</Link>} />
    </Card>
  );
}
